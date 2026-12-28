#!/bin/bash
#SBATCH --job-name=step1_bs1_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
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
import gc, json
from pathlib import Path
import torch
from transformers import AutoTokenizer

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.eval.eval_phase2_suite import benchmark_bs1_latency
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_colar_codec_gen import load_frozen_codec
from dlm.train.train_phase2_colar import build_colar_model
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

splits = load_gsm8k_aug_splits(mode="cot", seed=0)
test_200 = splits["test"][:200]
out = {}

for rdir in ["outputs/m2_colar_7mod_c4_s0", "outputs/m2_colar_ca_b12_4_s0"]:
    p = Path(rdir) / "colar_final.pt"
    if not p.exists():
        continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,v_proj")).split(",") if m.strip()]
    model = build_colar_model(
        model_name="$MODEL",
        system=cfg["system"],
        c=int(cfg["c"]),
        c_prime=int(cfg["c_prime"]),
        K=int(cfg["K"]),
        refine_steps=int(cfg["refine_steps"]),
        lora_r=int(cfg.get("lora_r", 128)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        base_dtype=dtype,
        device=device,
        gradient_checkpointing=False,
        target_modules=mods,
        identical_tokens=bool(cfg.get("identical_tokens", False)),
        chunk_strategy=cfg.get("chunk_strategy"),
        c_expr=int(cfg.get("c_expr", 12)),
        c_res=int(cfg.get("c_res", 4)),
        max_cot_len=int(cfg.get("max_cot_len", 160)),
    )
    model.load_state_dict(ck["state_dict"], strict=False)
    eff = benchmark_bs1_latency(model, test_200, is_mtp=False)
    out[Path(rdir).name] = eff
    Path(rdir, "efficiency_bs1.json").write_text(json.dumps(eff, indent=2))
    print(f"[bs=1 {Path(rdir).name}] {eff['ms_per_sample']:.1f} ms/ex | #L={eff['mean_steps']:.2f} | KV={eff['mean_kv_kb']:.1f} KB")
    del model
    gc.collect()
    torch.cuda.empty_cache()

for rdir in ["outputs/m2_compute_aware_gen_b12_4_s1", "outputs/m2_compute_aware_gen_b12_4_s2"]:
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
    out[Path(rdir).name] = eff
    Path(rdir, "efficiency_bs1.json").write_text(json.dumps(eff, indent=2))
    print(f"[bs=1 {Path(rdir).name}] {eff['ms_per_sample']:.1f} ms/ex | #L={eff['mean_steps']:.2f} | KV={eff['mean_kv_kb']:.1f} KB")
    del model, llm, base, codec
    gc.collect()
    torch.cuda.empty_cache()

Path("outputs/step1_bs1_efficiency.json").write_text(json.dumps(out, indent=2))
PY
