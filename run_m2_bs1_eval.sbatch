#!/bin/bash
#SBATCH --job-name=m2_bs1_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --mem=24G
#SBATCH --time=00:45:00

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"

python - <<PY
import gc, json, re, time
from pathlib import Path
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.ood_math import load_ood_math_split
from dlm.data.prosqa import load_prosqa_split
from dlm.eval.eval_phase2_suite import benchmark_bs1_latency
from dlm.eval.gsm8k_metrics import score_prediction, summarize_results
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_colar_codec_gen import load_frozen_codec
from dlm.train.train_llm_baseline import evaluate_split
from dlm.train.train_phase2_token_mtp import compute_kv_cache_kb

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

splits = load_gsm8k_aug_splits(mode="cot", seed=0)
test_200 = splits["test"][:200]

# 1. Fixed 2-candidate ProsQA shortcut audit
prosqa = load_prosqa_split("test", local_path="data/prosqa/prosqa_test.json")
cand_re = re.compile(r"Is\s+([A-Za-z0-9_-]+)\s+(?:an?|the)\s+([A-Za-z0-9_-]+)\s+or\s+(?:(?:an?|the)\s+)?([A-Za-z0-9_-]+)\?", re.I)
c1_hits = c2_hits = freq_hits = n_parsed = 0
for ex in prosqa:
    m = cand_re.search(ex.question)
    if not m:
        continue
    n_parsed += 1
    c1, c2 = m.group(2).lower(), m.group(3).lower()
    ans_tok = ex.answer.strip().rstrip(".").split()[-1].lower()
    if ans_tok == c1:
        c1_hits += 1
    elif ans_tok == c2:
        c2_hits += 1
    premise = ex.question.rsplit(".", 1)[0].lower()
    n1 = len(re.findall(rf"\b{re.escape(c1)}\b", premise))
    n2 = len(re.findall(rf"\b{re.escape(c2)}\b", premise))
    pred = c1 if n1 >= n2 else c2
    if pred == ans_tok:
        freq_hits += 1
audit_out = {
    "n": n_parsed,
    "random_chance": 0.5,
    "first_cand_acc": c1_hits / max(1, n_parsed),
    "second_cand_acc": c2_hits / max(1, n_parsed),
    "premise_freq_acc": freq_hits / max(1, n_parsed),
    "max_heuristic_acc": max(c1_hits, c2_hits, freq_hits) / max(1, n_parsed),
}
Path("outputs/prosqa_shortcut_audit.json").write_text(json.dumps(audit_out, indent=2))
print("[prosqa audit]", audit_out)

# 2. True bs=1 latency + KV + VRAM across M1 & M2 CodecTargetCoLaR checkpoints
codec_runs = [
    "outputs/m2_compute_aware_gen_b12_4_s0",
    "outputs/m2_local_colar_gen_r5_s0",
    "outputs/m2_res_colar_gen_r5_lam0.1_s0",
    "outputs/local_colar_gen_r1_s0",
    "outputs/causal_q_colar_gen_r1_s0",
]
bs1_eff = {}
for rdir in codec_runs:
    p = Path(rdir) / "colar_codec_gen_final.pt"
    if not p.exists():
        continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    codec = load_frozen_codec(cfg["codec_ckpt"], device, dtype, model_name_override="$MODEL")
    ctok = AutoTokenizer.from_pretrained("$MODEL")
    if ctok.pad_token is None:
        ctok.pad_token = ctok.eos_token
    tok = AutoTokenizer.from_pretrained("$MODEL")
    tok.add_special_tokens({"pad_token": "[PAD]"})
    base = AutoModelForCausalLM.from_pretrained("$MODEL", dtype=dtype)
    base.resize_token_embeddings(len(tok))
    base.generation_config.pad_token_id = tok.pad_token_id
    base.generation_config.eos_token_id = tok.eos_token_id
    mods = [m.strip() for m in cfg["target_modules"].split(",") if m.strip()]
    lcfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]), lora_dropout=0.05, target_modules=mods)
    llm = get_peft_model(base, lcfg)
    model = CodecTargetCoLaR(llm=llm, tokenizer=tok, codec=codec, codec_tokenizer=ctok, max_cot_len=codec.cfg.max_cot_len).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)
    eff = benchmark_bs1_latency(model, test_200, is_mtp=False)
    bs1_eff[Path(rdir).name] = eff
    Path(rdir, "efficiency_bs1.json").write_text(json.dumps(eff, indent=2))
    print(f"[bs=1 {Path(rdir).name}] {eff['ms_per_sample']:.1f} ms/ex | KV={eff['mean_kv_kb']:.1f} KB | VRAM={eff['peak_vram_mb']:.0f} MB")
    del model, llm, base, codec
    gc.collect()
    torch.cuda.empty_cache()

Path("outputs/m2_bs1_efficiency.json").write_text(json.dumps(bs1_eff, indent=2))

# 3. Phase 1a CoT / No-CoT OOD + bs=1 latency/KV (seed 0)
ood_splits = {ds: load_ood_math_split(ds) for ds in ["svamp", "gsm_hard", "multiarith"]}
p1a_summary = {}
for name, mode in [("phase1a_cot_s0", "cot"), ("phase1a_nocot_s0", "no_cot")]:
    ckpt_dir = Path("outputs") / name / "ckpt_final"
    if not ckpt_dir.exists():
        continue
    tok = AutoTokenizer.from_pretrained("$MODEL")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained("$MODEL", dtype=dtype)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()
    max_gen = 160 if mode == "cot" else 32
    ood_res = {ds: evaluate_split(model, tok, exs, device, 32, max_gen, dtype) for ds, exs in ood_splits.items()}

    # bs=1 latency + KV footprint on n=200
    orig_side = tok.padding_side
    tok.padding_side = "left"
    model.config.use_cache = True
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    for ex in test_200[:2]:
        enc = tok([ex.prompt], return_tensors="pt", add_special_tokens=True).to(device)
        with torch.amp.autocast("cuda", dtype=dtype):
            model.generate(**enc, max_new_tokens=max_gen, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    kv_tot = 0
    for ex in test_200:
        enc = tok([ex.prompt], return_tensors="pt", add_special_tokens=True).to(device)
        with torch.amp.autocast("cuda", dtype=dtype):
            gen_ids = model.generate(**enc, max_new_tokens=max_gen, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        kv_tot += int(gen_ids.shape[1])
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    tok.padding_side = orig_side
    mean_kv = kv_tot / len(test_200)
    eff = {
        "n_samples": len(test_200),
        "ms_per_sample": (elapsed / len(test_200)) * 1000.0,
        "mean_kv_tokens": mean_kv,
        "mean_kv_kb": compute_kv_cache_kb(model, mean_kv),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024),
    }
    p1a_summary[name] = {"ood": {k: v["answer_accuracy"] for k, v in ood_res.items()}, "eff": eff}
    print(f"[{name}] OOD={p1a_summary[name]['ood']} | {eff}")
    del model, base
    gc.collect()
    torch.cuda.empty_cache()

Path("outputs/phase1a_ood_and_eff.json").write_text(json.dumps(p1a_summary, indent=2))
PY
