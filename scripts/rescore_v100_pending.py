#!/usr/bin/env python3
"""Standalone read-only V100 FP16 rescores for pending items in results_log.md (2026-12-27).

Writes exclusively under --out-dir (default: outputs/audit_rescores_v100_20261227/).
Never modifies checkpoints, dlm/, outputs/m3_*/, outputs/sched_*/, or outputs/audit_rescores_20261225/.

Phases:
  A. [ACTIVE — Table 8] M3 No-CoT SFT (m3_nocot_10ep_s{0..2}, max_new_tokens=32)
     fixed-regex rescore on SVAMP (n=300) and MultiArith (n=180).
  B. [POST-PLAN EXTENSION — Table 8 footnote] Scheduled-sampling 1-ep pilots
     (sched_stop_rb_s0, sched_ss035_sw10_rb_s0, sched_ss035_sw13_rb_s0)
     exact-Decimal rescore on GSM-Hard (n=1,319).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from dlm.data.ood_math import load_ood_math_split
from dlm.eval.gsm8k_metrics import _FINAL_HASH_RE, extract_final_answer
from dlm.train.train_llm_baseline import evaluate_split
from dlm.train.train_phase2_colar import extract_colar_pred_answer
from scripts.run_residual_rescores import (
    DEFAULT_MODEL,
    RunSpec,
    _atomic_write_json,
    _build_codec_gen_model,
    _eval_latent_gsm_hard,
    _query_gpu_name,
    _score_gsm_hard_rows,
    _write_jsonl,
)

DEFAULT_OUT_DIR = "outputs/audit_rescores_v100_20261227"

NOCOT_SPECS: Tuple[RunSpec, ...] = tuple(
    RunSpec(f"m3_nocot_10ep_s{s}", "baseline_nocot", "m3_nocot_ood_fixed_regex") for s in (0, 1, 2)
)

SCHED_SPECS: Tuple[RunSpec, ...] = (
    RunSpec(
        "sched_stop_rb_s0",
        "codec_gen",
        "post_plan_sched_gsm_hard",
        note="[POST-PLAN EXTENSION] 1-ep p_ss 0->0.5, sw=2.5 from m3_route_b_10ep_s0",
    ),
    RunSpec(
        "sched_ss035_sw10_rb_s0",
        "codec_gen",
        "post_plan_sched_gsm_hard",
        note="[POST-PLAN EXTENSION] 1-ep p_ss 0->0.35, sw=1.0 from m3_route_b_10ep_s0",
    ),
    RunSpec(
        "sched_ss035_sw13_rb_s0",
        "codec_gen",
        "post_plan_sched_gsm_hard",
        note="[POST-PLAN EXTENSION] 1-ep p_ss 0->0.35, sw=1.3 from m3_route_b_10ep_s0",
    ),
)


def summarize_seed_values(values: Sequence[float]) -> Dict[str, Any]:
    """Compute mean, population std (ddof=0), and sample std (ddof=1) explicitly."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std_ddof0": None, "std_ddof1": None, "values": []}
    mean = sum(vals) / n
    ss = sum((v - mean) ** 2 for v in vals)
    return {
        "n": n,
        "mean": mean,
        "std_ddof0": math.sqrt(ss / n),
        "std_ddof1": math.sqrt(ss / (n - 1)) if n > 1 else 0.0,
        "values": vals,
    }


def _load_old_ood_acc(run_dir: Path, split_name: str) -> Optional[float]:
    p = run_dir / "metrics_ood.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
        blk = data.get(split_name, {})
        if isinstance(blk, dict) and "answer_accuracy" in blk:
            return float(blk["answer_accuracy"])
    except Exception:
        return None
    return None


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_nocot_ood_phase(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    out_dir: Path,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ood_splits = {
        "svamp": load_ood_math_split("svamp"),
        "multiarith": load_ood_math_split("multiarith"),
    }
    per_run: Dict[str, Any] = {}
    for spec in NOCOT_SPECS:
        run_dir = Path("outputs") / spec.name
        res_dir = out_dir / "nocot_ood" / spec.name
        res_json = res_dir / "metrics_fixed.json"
        if skip_existing and res_json.exists():
            per_run[spec.name] = json.loads(res_json.read_text())
            print(f"[nocot-ood skip] loaded existing {res_json}", flush=True)
            continue
        ckpt_dir = run_dir / "ckpt_final"
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_dir}")

        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
        model.eval()

        res_dir.mkdir(parents=True, exist_ok=True)
        entry: Dict[str, Any] = {
            "name": spec.name,
            "family": spec.family,
            "max_new_tokens": 32,
            "dtype": str(dtype),
            "splits": {},
        }
        for sp_name, exs in ood_splits.items():
            tmp_raw = res_dir / f"preds_{sp_name}_raw.jsonl"
            sp_metrics = evaluate_split(
                model,
                tok,
                list(exs),
                device,
                batch_size=batch_size,
                max_new_tokens=32,
                amp_dtype=dtype,
                grad_ckpt=False,
                save_preds_path=str(tmp_raw),
            )
            raw_rows = [json.loads(ln) for ln in tmp_raw.read_text().splitlines() if ln.strip()]
            pred_texts = [r["pred_text"] for r in raw_rows]
            ext_preds = [
                (_FINAL_HASH_RE.findall(t)[-1] if _FINAL_HASH_RE.findall(t) else (extract_final_answer(t) or ""))
                for t in pred_texts
            ]
            dec_summary, annot_rows = _score_gsm_hard_rows(
                exs, pred_texts, ext_preds, use_answer_only_wrap=False
            )
            sp_metrics["exact_decimal_accuracy"] = dec_summary["exact_decimal_accuracy"]
            sp_metrics["exact_decimal_parsed"] = dec_summary["exact_decimal_parsed"]
            sp_metrics["n_float_vs_decimal_diff"] = dec_summary["n_float_vs_decimal_diff"]
            _write_jsonl(res_dir / f"preds_{sp_name}.jsonl", annot_rows)
            if tmp_raw.exists():
                tmp_raw.unlink()

            old_acc = _load_old_ood_acc(run_dir, sp_name)
            new_acc = float(sp_metrics["answer_accuracy"])
            entry["splits"][sp_name] = {
                "n": len(exs),
                "old_answer_accuracy": old_acc,
                "new_answer_accuracy": new_acc,
                "delta_pp": ((new_acc - old_acc) * 100.0) if old_acc is not None else None,
                "metrics": sp_metrics,
            }
            print(
                f"[nocot-ood {spec.name} {sp_name}] n={len(exs)} new={new_acc*100:.2f}% "
                f"dec={dec_summary['exact_decimal_accuracy']*100:.2f}% "
                f"parsed={dec_summary['exact_decimal_parsed']}/{len(exs)} "
                f"F!=D={dec_summary['n_float_vs_decimal_diff']} "
                f"old={f'{old_acc*100:.2f}%' if old_acc is not None else 'N/A'}",
                flush=True,
            )

        _atomic_write_json(res_json, entry)
        per_run[spec.name] = entry
        del model, base
        _cleanup(device)

    agg: Dict[str, Any] = {}
    for sp_name in ("svamp", "multiarith"):
        new_vals = [per_run[s.name]["splits"][sp_name]["new_answer_accuracy"] for s in NOCOT_SPECS]
        dec_vals = [per_run[s.name]["splits"][sp_name]["metrics"]["exact_decimal_accuracy"] for s in NOCOT_SPECS]
        old_vals = [
            per_run[s.name]["splits"][sp_name]["old_answer_accuracy"]
            for s in NOCOT_SPECS
            if per_run[s.name]["splits"][sp_name]["old_answer_accuracy"] is not None
        ]
        agg[sp_name] = {
            "n": len(ood_splits[sp_name]),
            "new_answer_accuracy": summarize_seed_values(new_vals),
            "exact_decimal_accuracy": summarize_seed_values(dec_vals),
            "old_answer_accuracy": summarize_seed_values(old_vals) if len(old_vals) == len(NOCOT_SPECS) else None,
        }

    out = {
        "phase": "nocot_svamp_multiarith_fixed_regex",
        "max_new_tokens": 32,
        "dtype": str(dtype),
        "host": socket.gethostname(),
        "gpu": _query_gpu_name(),
        "note": "Evaluated on V100 FP16 (m3_nocot_10ep trained on V100 FP16); ID/GSM-Hard were rescored on 3g.40gb MIG BF16 in job 1156580.",
        "aggregate": agg,
        "runs": per_run,
    }
    _atomic_write_json(out_dir / "nocot_svamp_multiarith_summary.json", out)
    return out


def run_sched_gsm_hard_phase(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    out_dir: Path,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    gsm_hard_exs = load_ood_math_split("gsm_hard")
    per_run: Dict[str, Any] = {}
    for spec in SCHED_SPECS:
        run_dir = Path("outputs") / spec.name
        gh_dir = out_dir / "sched_gsm_hard" / spec.name
        gh_json = gh_dir / "metrics_gsm_hard.json"
        if skip_existing and gh_json.exists():
            per_run[spec.name] = json.loads(gh_json.read_text())
            print(f"[sched-gh skip] loaded existing {gh_json}", flush=True)
            continue
        if not (run_dir / "colar_codec_gen_final.pt").exists():
            raise FileNotFoundError(f"Missing checkpoint: {run_dir / 'colar_codec_gen_final.pt'}")

        model, _, max_lat_fwd = _build_codec_gen_model(
            run_dir, model_name, device, dtype, is_peak_dual=False
        )
        gh_metrics, rows = _eval_latent_gsm_hard(
            model,
            gsm_hard_exs,
            batch_size=batch_size,
            max_n_latent_forward=max_lat_fwd,
            max_new_tokens=24,
            extractor=extract_colar_pred_answer,
            is_mtp=False,
        )
        del model
        _cleanup(device)

        gh_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(gh_dir / "preds_gsm_hard.jsonl", rows)
        old_acc = _load_old_ood_acc(run_dir, "gsm_hard")
        new_acc = float(gh_metrics["answer_accuracy"])
        entry: Dict[str, Any] = {
            "name": spec.name,
            "group": spec.group,
            "family": spec.family,
            "note": spec.note,
            "max_n_latent_forward": max_lat_fwd,
            "max_new_tokens": 24,
            "dtype": str(dtype),
            "n": len(gsm_hard_exs),
            "old_gsm_hard": old_acc,
            "new_gsm_hard": new_acc,
            "delta_pp": ((new_acc - old_acc) * 100.0) if old_acc is not None else None,
            "metrics": gh_metrics,
        }
        _atomic_write_json(gh_json, entry)
        per_run[spec.name] = entry
        old_str = f"{old_acc*100:.2f}%" if old_acc is not None else "N/A"
        delta_str = f"{entry['delta_pp']:+.2f}pp" if entry["delta_pp"] is not None else "N/A"
        print(
            f"[sched-gh {spec.name}] n={len(gsm_hard_exs)} new={new_acc*100:.2f}% "
            f"dec={gh_metrics['exact_decimal_accuracy']*100:.2f}% "
            f"parsed={gh_metrics['exact_decimal_parsed']}/{len(gsm_hard_exs)} "
            f"F!=D={gh_metrics['n_float_vs_decimal_diff']} "
            f"old={old_str} d={delta_str}",
            flush=True,
        )

    out = {
        "phase": "sched_pilots_gsm_hard_exact_decimal",
        "tag": "[POST-PLAN EXTENSION]",
        "n": len(gsm_hard_exs),
        "dtype": str(dtype),
        "host": socket.gethostname(),
        "gpu": _query_gpu_name(),
        "note": "Individual s0 hyperparameter pilots (never averaged across configs). V100 FP16 evaluation.",
        "runs": per_run,
    }
    _atomic_write_json(out_dir / "sched_gsm_hard_summary.json", out)
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone V100 FP16 rescores for pending results_log.md entries")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--no-skip-existing", action="store_true")
    p.add_argument("--only", choices=["all", "nocot_ood", "sched_gsm_hard"], default="all")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32
    skip_existing = not args.no_skip_existing

    print(
        f"[rescore_v100_pending] args={args} | device={device} | dtype={dtype} | gpu={_query_gpu_name()}",
        flush=True,
    )
    t0 = time.monotonic()
    if args.only in ("all", "nocot_ood"):
        run_nocot_ood_phase(args.model_name, device, dtype, args.batch_size, out_dir, skip_existing=skip_existing)
    if args.only in ("all", "sched_gsm_hard"):
        run_sched_gsm_hard_phase(args.model_name, device, dtype, args.batch_size, out_dir, skip_existing=skip_existing)
    print(f"[rescore_v100_pending] DONE in {time.monotonic() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
