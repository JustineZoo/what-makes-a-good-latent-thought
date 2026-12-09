#!/bin/bash
#SBATCH --job-name=fix_c2_gh
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p regular,full
#SBATCH --qos=high
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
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
import gc, json, statistics
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from dlm.data.ood_math import load_ood_math_split
from dlm.train.train_llm_baseline import evaluate_split
from dlm.train.train_phase2_colar import build_colar_model, evaluate_phase2_colar

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32
gsm_hard = load_ood_math_split("gsm_hard")
print(f"[setup] Loaded gsm_hard n={len(gsm_hard)} on {device} ({dtype})", flush=True)

# 1. Re-score Phase 1a (3-seed CoT and No-CoT)
p1a_3_path = Path("outputs/phase1a_3seed_ood_eff.json")
p1a_1_path = Path("outputs/phase1a_ood_and_eff.json")
p1a_3 = json.loads(p1a_3_path.read_text()) if p1a_3_path.exists() else {}
p1a_1 = json.loads(p1a_1_path.read_text()) if p1a_1_path.exists() else {}

tok = AutoTokenizer.from_pretrained("$MODEL")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

for name, mode in [
    ("phase1a_cot_s0", "cot"),
    ("phase1a_cot_s1", "cot"),
    ("phase1a_cot_s2", "cot"),
    ("phase1a_nocot_s0", "no_cot"),
    ("phase1a_nocot_s1", "no_cot"),
    ("phase1a_nocot_s2", "no_cot"),
]:
    ckpt_dir = Path("outputs") / name / "ckpt_final"
    base = AutoModelForCausalLM.from_pretrained("$MODEL", dtype=dtype)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()
    max_gen = 160 if mode == "cot" else 32
    res = evaluate_split(model, tok, gsm_hard, device, 32, max_gen, dtype)
    acc = float(res["answer_accuracy"])
    old_acc = p1a_3.get(name, {}).get("ood", {}).get("gsm_hard")
    if name in p1a_3:
        p1a_3[name]["ood"]["gsm_hard"] = acc
    if name in p1a_1:
        p1a_1[name]["ood"]["gsm_hard"] = acc
    print(f"[{name}] GSM-Hard: {old_acc*100 if old_acc is not None else -1:.2f}% -> {acc*100:.2f}%", flush=True)
    del model, base
    gc.collect()
    torch.cuda.empty_cache()

for mode_key in ("cot", "nocot"):
    rows = [p1a_3[f"phase1a_{mode_key}_s{s}"] for s in (0, 1, 2) if f"phase1a_{mode_key}_s{s}" in p1a_3]
    if rows:
        vals = [r["ood"]["gsm_hard"] for r in rows]
        p1a_3["aggregate"][mode_key]["gsm_hard_mean"] = statistics.mean(vals)
        p1a_3["aggregate"][mode_key]["gsm_hard_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"[Phase1a {mode_key}] GSM-Hard mean={statistics.mean(vals)*100:.2f}% ddof1={statistics.stdev(vals)*100:.2f}% ddof0={statistics.pstdev(vals)*100:.2f}%", flush=True)

if p1a_3:
    p1a_3_path.write_text(json.dumps(p1a_3, indent=2))
if p1a_1:
    p1a_1_path.write_text(json.dumps(p1a_1, indent=2))

# 2. Re-score remaining 2-mod c=5/c=6 full_p2a rows
for group, dirs in [
    ("full_p2a_colar_c5_cp6", [f"outputs/full_p2a_colar_c5_cp6_s{s}" for s in (0, 1, 2)]),
    ("full_p2a_colar_c1_c5_cp6", [f"outputs/full_p2a_colar_c1_c5_cp6_s{s}" for s in (0, 1, 2)]),
    ("full_p2a_colar_c1_c2_c5_cp6", [f"outputs/full_p2a_colar_c1_c2_c5_cp6_s{s}" for s in (0, 1, 2)]),
]:
    vals = []
    for d_str in dirs:
        d = Path(d_str)
        ck = torch.load(d / "colar_final.pt", map_location="cpu", weights_only=False)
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
        res = evaluate_phase2_colar(model, gsm_hard, batch_size=64, max_new_tokens=24)
        ood_p = d / "metrics_ood.json"
        ood = json.loads(ood_p.read_text()) if ood_p.exists() else {}
        old_acc = ood.get("gsm_hard", {}).get("answer_accuracy")
        ood["gsm_hard"] = res
        ood_p.write_text(json.dumps(ood, indent=2))
        acc = float(res["answer_accuracy"])
        vals.append(acc)
        print(f"[{d.name}] GSM-Hard: {old_acc*100 if old_acc is not None else -1:.2f}% -> {acc*100:.2f}%", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(f"[{group}] GSM-Hard mean={statistics.mean(vals)*100:.2f}% ddof1={statistics.stdev(vals)*100:.2f}% ddof0={statistics.pstdev(vals)*100:.2f}%", flush=True)
PY
