"""Recheck the three discrepant s0 GSM8K families, preserving both predictions per example."""
import gc
import json
from pathlib import Path
import sys

from scripts.current_runs import MODEL, require


def paired(examples, rows):
    for predictions in rows:
        require(len(predictions) == len(examples), "incomplete split")
        for i, (p, ex) in enumerate(zip(predictions, examples)):
            require((p["idx"], p["question"], p["gold"]) == (i, ex.question, ex.answer), "unaligned predictions")
            require(type(p["answer_correct"]) is bool, "invalid score")
    return dict(n=len(examples), correct=[sum(p["answer_correct"] for p in ps) for ps in rows],
                raw_flips=sum(a.get("raw_pred", a.get("pred_text")) != b.get("raw_pred", b.get("pred_text"))
                              for a, b in zip(*rows)),
                score_flips=sum(a["answer_correct"] != b["answer_correct"] for a, b in zip(*rows)))


def main(out):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
    from dlm.data.prontoqa_nl import assert_disjoint_splits
    from dlm.train.train_phase2_colar import evaluate_phase2_colar
    from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen
    from dlm.train.train_llm_baseline import evaluate_split
    from scripts.bench_m3_bs1_matched import load_colar_for_review
    from scripts.eval_verifier_risk_coverage import load_route_b_model

    device, dtype = torch.device("cuda"), torch.bfloat16
    splits = load_gsm8k_aug_splits(mode="cot", seed=0)
    assert_disjoint_splits(splits)
    ex = splits["test"]
    require(len(ex) == 1319, "wrong test set")
    del splits
    for family in ("route_b", "colar7", "nocot"):
        torch.manual_seed(0)
        d = Path(f"outputs/m3_{family}_10ep_s0")
        if family == "route_b":
            model, cfg = load_route_b_model(d, MODEL, device, dtype)
            cap = int(cfg.get("max_n_latent_forward", 64))
        elif family == "colar7":
            model, cap = load_colar_for_review(d, MODEL, device, dtype)
        else:
            tok = AutoTokenizer.from_pretrained(MODEL)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype),
                                              str(d / "ckpt_final")).to(device)
        rows = []
        for bs in (1, 32):
            path = out / f"{family}_bs{bs}.jsonl"
            print(f"greedy {d} bs={bs} n={len(ex)} BF16 -> {path}", flush=True)
            if family == "nocot":
                metrics = evaluate_split(model, tok, ex, device, batch_size=bs, max_new_tokens=32,
                                         amp_dtype=dtype, grad_ckpt=False, save_preds_path=str(path))
            else:
                evaluate = evaluate_codec_colar_gen if family == "route_b" else evaluate_phase2_colar
                metrics = evaluate(model, ex, batch_size=bs, max_n_latent_forward=cap, save_preds_path=str(path))
            path.with_suffix(".json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
            rows.append([json.loads(line) for line in path.read_text().splitlines()])
        result = paired(ex, rows)
        print(family, result, flush=True)
        (out / f"{family}_paired.json").write_text(json.dumps(result, indent=2))
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
