#!/bin/bash
#SBATCH --job-name=p1a_s12_eval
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
import gc, json, statistics, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.ood_math import load_ood_math_split
from dlm.train.train_llm_baseline import evaluate_split
from dlm.train.train_phase2_token_mtp import compute_kv_cache_kb

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

splits = load_gsm8k_aug_splits(mode="cot", seed=0)
test_200 = splits["test"][:200]
ood_splits = {ds: load_ood_math_split(ds) for ds in ["svamp", "gsm_hard", "multiarith"]}

s0_p = Path("outputs/phase1a_ood_and_eff.json")
results = json.loads(s0_p.read_text()) if s0_p.exists() else {}

for name, mode in [
    ("phase1a_cot_s1", "cot"),
    ("phase1a_cot_s2", "cot"),
    ("phase1a_nocot_s1", "no_cot"),
    ("phase1a_nocot_s2", "no_cot"),
]:
    ckpt_dir = Path("outputs") / name / "ckpt_final"
    if not ckpt_dir.exists():
        print(f"[skip] missing {ckpt_dir}")
        continue
    tok = AutoTokenizer.from_pretrained("$MODEL")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained("$MODEL", dtype=dtype)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()
    max_gen = 160 if mode == "cot" else 32
    ood_res = {ds: evaluate_split(model, tok, exs, device, 32, max_gen, dtype) for ds, exs in ood_splits.items()}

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
    results[name] = {"ood": {k: v["answer_accuracy"] for k, v in ood_res.items()}, "eff": eff}
    print(f"[{name}] OOD={results[name]['ood']} | {eff}")
    del model, base
    gc.collect()
    torch.cuda.empty_cache()

agg = {}
for mode_key in ("cot", "nocot"):
    rows = [results[f"phase1a_{mode_key}_s{s}"] for s in (0, 1, 2) if f"phase1a_{mode_key}_s{s}" in results]
    if rows:
        agg[mode_key] = {
            "n_seeds": len(rows),
            "svamp_mean": statistics.mean(r["ood"]["svamp"] for r in rows),
            "svamp_std": statistics.stdev(r["ood"]["svamp"] for r in rows) if len(rows) > 1 else 0.0,
            "gsm_hard_mean": statistics.mean(r["ood"]["gsm_hard"] for r in rows),
            "gsm_hard_std": statistics.stdev(r["ood"]["gsm_hard"] for r in rows) if len(rows) > 1 else 0.0,
            "multiarith_mean": statistics.mean(r["ood"]["multiarith"] for r in rows),
            "multiarith_std": statistics.stdev(r["ood"]["multiarith"] for r in rows) if len(rows) > 1 else 0.0,
            "ms_per_sample_mean": statistics.mean(r["eff"]["ms_per_sample"] for r in rows),
            "mean_kv_kb": statistics.mean(r["eff"]["mean_kv_kb"] for r in rows),
        }
results["aggregate"] = agg
Path("outputs/phase1a_3seed_ood_eff.json").write_text(json.dumps(results, indent=2))
print("[aggregate]", json.dumps(agg, indent=2))
PY
