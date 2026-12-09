"""Evaluate saved Stage-2 CodecTargetCoLaR checkpoints to backfill problem-level decodability."""

import argparse
import gc
import json
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen, load_frozen_codec

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"


def main(run_dirs, model_name: str = DEFAULT_MODEL):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32
    splits = load_gsm8k_aug_splits(mode="cot", seed=0)

    for rdir in run_dirs:
        d = Path(rdir)
        ckpt_p = d / "colar_codec_gen_final.pt"
        if not ckpt_p.exists():
            print(f"[skip] missing {ckpt_p}")
            continue
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        codec = load_frozen_codec(cfg["codec_ckpt"], device, dtype, model_name_override=model_name)
        ctok = AutoTokenizer.from_pretrained(model_name)
        if ctok.pad_token is None:
            ctok.pad_token = ctok.eos_token
        tok = AutoTokenizer.from_pretrained(model_name)
        tok.add_special_tokens({"pad_token": "[PAD]"})
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        base.resize_token_embeddings(len(tok))
        base.generation_config.pad_token_id = tok.pad_token_id
        base.generation_config.eos_token_id = tok.eos_token_id
        mods = [m.strip() for m in cfg["target_modules"].split(",") if m.strip()]
        lcfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(cfg["lora_r"]),
            lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=0.05,
            target_modules=mods,
        )
        llm = get_peft_model(base, lcfg)
        model = CodecTargetCoLaR(
            llm=llm,
            tokenizer=tok,
            codec=codec,
            codec_tokenizer=ctok,
            max_cot_len=codec.cfg.max_cot_len,
        ).to(device)
        model.load_state_dict(ck["state_dict"], strict=False)
        res = evaluate_codec_colar_gen(
            model,
            splits["test"],
            batch_size=int(cfg.get("eval_batch_size", 32)),
            max_n_latent_forward=int(cfg.get("max_n_latent_forward", 160)),
            eval_teacher_forced=False,
        )
        mp = d / "metrics_gsm8k.json"
        if mp.exists():
            old = json.loads(mp.read_text())
            old["decodability"] = res["decodability"]
            mp.write_text(json.dumps(old, indent=2))
        dec = res["decodability"]
        print(
            f"[{d.name}] StepFullDecod={dec['full_step_decodability']*100:.2f}% "
            f"| ProbAllSteps={dec['problem_full_step_decodability']*100:.2f}% "
            f"| ProbVal={dec['problem_value_decodability']*100:.2f}% "
            f"| ValidStep={dec['valid_step_rate']*100:.2f}%"
        )
        del model, llm, base, codec
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Backfill problem-level step decodability metrics")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    args = p.parse_args()
    main(args.run_dirs, model_name=args.model_name)
