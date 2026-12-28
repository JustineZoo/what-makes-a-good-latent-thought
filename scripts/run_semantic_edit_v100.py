#!/usr/bin/env python3
"""Standalone FP16 V100 runner & 3-seed summarizer for Route B Idea-2 semantic_edit audit.

Does NOT modify scripts/causal_latent_eval.py, dlm/, results_log.md, or outputs/causal_audit/.
All outputs are written strictly under --out-dir (default: outputs/v100_audit_20261226/semantic_edit_fp16).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from dlm.eval.gsm8k_metrics import nums_equal

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
DEFAULT_OUT_DIR = "outputs/v100_audit_20261226/semantic_edit_fp16"
REF_S0_BF16_SUMMARY = Path("outputs/causal_audit/gsm8k_route_b_semantic_summary.json")
REF_S0_BF16_CACHE = Path("outputs/causal_audit/gsm8k_route_b_cache_summary.json")
REF_S0_BF16_JSONL = Path("outputs/causal_audit/gsm8k_route_b_semantic.jsonl")


def _is_nonfinite_num(val: Any) -> bool:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return not math.isfinite(float(val))
    return False


def audit_semantic_records(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute exact outcome breakdown, verbatim round-trip check, oce-eq-ybase count, and NaN/Inf audit."""
    n_all = len(rows)
    u_rows = [r for r in rows if r.get("has_unique_y_cf")]
    n_u = len(u_rows)

    def _counts(arm: str, subset: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in subset:
            k = str(r[arm]["outcome_class"])
            out[k] = out.get(k, 0) + 1
        return out

    rt_cf_num_ok = sum(1 for r in rows if r.get("roundtrip_cf_ok"))
    rt_orig_num_ok = sum(1 for r in rows if r.get("roundtrip_orig_ok"))
    rt_cf_exact_str = sum(
        1 for r in rows if str(r.get("roundtrip_cf_decoded", "")) == str(r.get("cf_chunk_txt", ""))
    )
    rt_cf_strip_str = sum(
        1 for r in rows if str(r.get("roundtrip_cf_decoded", "")).strip() == str(r.get("cf_chunk_txt", "")).strip()
    )

    oce_rows = [r for r in u_rows if r["semantic_edit"]["outcome_class"] == "operand_copied_error"]
    oce_eq_ybase = [
        r for r in oce_rows
        if r["semantic_edit"].get("pred_num") is not None
        and r.get("y_base") is not None
        and nums_equal(float(r["semantic_edit"]["pred_num"]), float(r["y_base"]))
    ]
    nonfinite_hits: List[Dict[str, Any]] = []
    for r in rows:
        for fld in ("v_orig", "v_cf", "y_base", "y_cf"):
            if _is_nonfinite_num(r.get(fld)):
                nonfinite_hits.append({"idx": r.get("idx"), "field": fld, "val": str(r.get(fld))})
        for arm in ("pos_control", "semantic_edit", "zero", "mean_step"):
            if _is_nonfinite_num(r.get(arm, {}).get("pred_num")):
                nonfinite_hits.append({"idx": r.get("idx"), "field": f"{arm}.pred_num", "val": str(r[arm]["pred_num"])})

    sem_counts_u = _counts("semantic_edit", u_rows)
    pos_counts_u = _counts("pos_control", u_rows)
    pos_match_all = sum(
        1 for r in rows
        if r["pos_control"].get("pred_num") is not None
        and r.get("y_base") is not None
        and nums_equal(float(r["pos_control"]["pred_num"]), float(r["y_base"]))
    )
    local_uptake_all = {
        arm: (sum(1 for r in rows if r[arm]["local_operand_uptake"]) / n_all) if n_all > 0 else float("nan")
        for arm in ("pos_control", "semantic_edit", "zero", "mean_step")
    }
    return {
        "n_eligible_all": n_all,
        "n_unique_y_cf": n_u,
        "roundtrip_orig_num_ok": rt_orig_num_ok,
        "roundtrip_cf_num_ok": rt_cf_num_ok,
        "roundtrip_cf_exact_str_ok": rt_cf_exact_str,
        "roundtrip_cf_strip_str_ok": rt_cf_strip_str,
        "nonfinite_hits": nonfinite_hits,
        "pos_control_match_y_base_all": pos_match_all,
        "pos_control_match_rate_all": (pos_match_all / n_all) if n_all > 0 else float("nan"),
        "local_operand_uptake_all_eligible": local_uptake_all,
        "unique_ycf_outcome_counts": {
            arm: _counts(arm, u_rows) for arm in ("pos_control", "semantic_edit", "zero", "mean_step")
        },
        "unique_ycf_outcome_rates": {
            arm: {k: v / n_u for k, v in _counts(arm, u_rows).items()} if n_u > 0 else {}
            for arm in ("pos_control", "semantic_edit", "zero", "mean_step")
        },
        "semantic_oce_count": len(oce_rows),
        "semantic_oce_pred_eq_ybase_count": len(oce_eq_ybase),
        "semantic_oce_pred_eq_ybase_idxs": [int(r["idx"]) for r in oce_eq_ybase],
        "semantic_faithful_rate": (sem_counts_u.get("faithful_e2e", 0) / n_u) if n_u > 0 else float("nan"),
        "semantic_oce_rate": (sem_counts_u.get("operand_copied_error", 0) / n_u) if n_u > 0 else float("nan"),
        "semantic_bypass_rate": (sem_counts_u.get("bypass", 0) / n_u) if n_u > 0 else float("nan"),
        "semantic_collapse_rate": (sem_counts_u.get("collapse", 0) / n_u) if n_u > 0 else float("nan"),
        "semantic_other_drift_rate": (sem_counts_u.get("other_drift", 0) / n_u) if n_u > 0 else float("nan"),
        "pos_bypass_labeled_count": pos_counts_u.get("bypass", 0),
    }


def check_tensor_finiteness(seed_dir: Path) -> Dict[str, Any]:
    import torch

    out: Dict[str, Any] = {}
    means_p = seed_dir / "gsm8k_route_b_val_means.pt"
    if means_p.exists():
        mp = torch.load(means_p, map_location="cpu", weights_only=False)
        bad_steps = [int(k) for k, v in mp["mu_by_step"].items() if not bool(torch.isfinite(v).all().item())]
        g_ok = (mp["mu_global"] is None) or bool(torch.isfinite(mp["mu_global"]).all().item())
        out["val_means_split"] = mp.get("split")
        out["val_means_n_val"] = mp.get("n_val_examples")
        out["val_means_bad_steps"] = bad_steps
        out["val_means_global_finite"] = g_ok
    lat_p = seed_dir / "gsm8k_route_b_baseline_latents_test.pt"
    if lat_p.exists():
        lp = torch.load(lat_p, map_location="cpu", weights_only=False)
        n_bad = 0
        n_tot = 0
        for zl in lp["z_lists"]:
            for z in zl:
                n_tot += 1
                if not bool(torch.isfinite(z).all().item()):
                    n_bad += 1
        out["baseline_latents_total"] = n_tot
        out["baseline_latents_nonfinite"] = n_bad
    return out


def format_verbatim_traces(
    seed_label: str,
    sem_rows: Sequence[Mapping[str, Any]],
    cache_by_idx: Mapping[int, Mapping[str, Any]],
) -> str:
    u_rows = [r for r in sem_rows if r.get("has_unique_y_cf")]
    picked: List[tuple[str, Mapping[str, Any]]] = []

    def _pick(tag: str, pred_fn, limit: int) -> None:
        cnt = 0
        for r in u_rows:
            if pred_fn(r):
                picked.append((tag, r))
                cnt += 1
                if cnt >= limit:
                    break

    _pick("faithful_e2e", lambda r: r["semantic_edit"]["outcome_class"] == "faithful_e2e", 2)
    # Include any pred==y_base case inside operand_copied_error first
    _pick(
        "operand_copied_error(pred==y_base)",
        lambda r: r["semantic_edit"]["outcome_class"] == "operand_copied_error"
        and r["semantic_edit"].get("pred_num") is not None
        and nums_equal(float(r["semantic_edit"]["pred_num"]), float(r["y_base"])),
        1,
    )
    _pick(
        "operand_copied_error",
        lambda r: r["semantic_edit"]["outcome_class"] == "operand_copied_error"
        and not (
            r["semantic_edit"].get("pred_num") is not None
            and nums_equal(float(r["semantic_edit"]["pred_num"]), float(r["y_base"]))
        ),
        2,
    )
    _pick("pos_control", lambda r: True, 1)
    for cls_name in ("bypass", "collapse", "other_drift"):
        _pick(cls_name, lambda r, c=cls_name: r["semantic_edit"]["outcome_class"] == c, 2)

    lines: List[str] = [f"=== VERBATIM TRACES ({seed_label}) ==="]
    for tag, r in picked:
        idx = int(r["idx"])
        c_row = cache_by_idx.get(idx, {})
        q = c_row.get("question", "<missing>")
        base_chunks = c_row.get("decoded_chunks", [])
        base_trace = c_row.get("decoded_trace", "")
        sem = r["semantic_edit"]
        pos = r["pos_control"]
        lines.append(f"\n[{tag}] idx={idx} t={r['t']} chunk_j={r['chunk_j']} ambig_q={r.get('ambiguous_with_q_const')}")
        lines.append(f"  prompt: Question: {q}")
        lines.append(f"  baseline_chunks: {base_chunks}")
        lines.append(f"  baseline_trace: {base_trace!r} | y_base={r['y_base']} y_cf={r['y_cf']}")
        lines.append(
            f"  edit_R4: {r['orig_chunk_txt']!r} (v={r['v_orig']}) -> {r['cf_chunk_txt']!r} (v'={r['v_cf']}) "
            f"| roundtrip_cf_decoded={r['roundtrip_cf_decoded']!r} (num_ok={r['roundtrip_cf_ok']}, exact_str={r['roundtrip_cf_decoded']==r['cf_chunk_txt']})"
        )
        if tag == "pos_control":
            lines.append(
                f"  pos_control: pred={pos['pred']!r} (num={pos['pred_num']}) outcome_class={pos['outcome_class']!r} "
                f"local_uptake={pos['local_operand_uptake']} cf_downstream_valid={pos['cf_downstream_valid_steps']}"
            )
        else:
            lines.append(
                f"  semantic_edit: pred={sem['pred']!r} (num={sem['pred_num']}) outcome_class={sem['outcome_class']!r} "
                f"local_uptake={sem['local_operand_uptake']} n_latent={sem['n_latent']}"
            )
            lines.append(f"  semantic_decoded_trace: {sem.get('decoded_trace', '')!r}")
    return "\n".join(lines) + "\n"


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    xs = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not xs:
        return {"mean": float("nan"), "std_ddof1": float("nan"), "n": 0}
    return {
        "mean": statistics.mean(xs),
        "std_ddof1": statistics.stdev(xs) if len(xs) >= 2 else 0.0,
        "n": len(xs),
        "values": xs,
    }


def _build_seed_metrics_row(seed_label: str, cache_sum: Mapping[str, Any], sem_audit: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "label": seed_label,
        "test_acc": float(cache_sum["test_acc"]),
        "n_eligible": int(sem_audit["n_eligible_all"]),
        "n_unique_y_cf": int(sem_audit["n_unique_y_cf"]),
        "local_uptake_semantic": float(sem_audit["local_operand_uptake_all_eligible"]["semantic_edit"]),
        "local_uptake_zero": float(sem_audit["local_operand_uptake_all_eligible"]["zero"]),
        "local_uptake_mean_step": float(sem_audit["local_operand_uptake_all_eligible"]["mean_step"]),
        "faithful_e2e_rate": float(sem_audit["semantic_faithful_rate"]),
        "oce_rate": float(sem_audit["semantic_oce_rate"]),
        "oce_pred_eq_ybase_count": int(sem_audit["semantic_oce_pred_eq_ybase_count"]),
        "bypass_rate": float(sem_audit["semantic_bypass_rate"]),
        "collapse_rate": float(sem_audit["semantic_collapse_rate"]),
        "other_drift_rate": float(sem_audit["semantic_other_drift_rate"]),
        "pos_control_match_rate": float(sem_audit["pos_control_match_rate_all"]),
        "roundtrip_cf_num_fail": int(sem_audit["n_eligible_all"]) - int(sem_audit["roundtrip_cf_num_ok"]),
        "roundtrip_cf_exact_str_fail": int(sem_audit["n_eligible_all"]) - int(sem_audit["roundtrip_cf_exact_str_ok"]),
        "nonfinite_hits": len(sem_audit["nonfinite_hits"]),
    }


def summarize_3seeds(out_dir: Path) -> Dict[str, Any]:
    from scripts import causal_latent_eval as cle

    per_seed_fp16: Dict[str, Dict[str, Any]] = {}
    for s in (0, 1, 2):
        sd = out_dir / f"s{s}"
        cs_p = sd / "gsm8k_route_b_cache_summary.json"
        sj_p = sd / "gsm8k_route_b_semantic.jsonl"
        if not cs_p.exists() or not sj_p.exists():
            raise FileNotFoundError(f"Missing outputs for s{s} in {sd}")
        cs = json.loads(cs_p.read_text())
        sa = audit_semantic_records(cle.read_jsonl(sj_p))
        per_seed_fp16[f"s{s}"] = _build_seed_metrics_row(f"s{s}_fp16", cs, sa)

    ref_s0_bf16 = None
    if REF_S0_BF16_CACHE.exists() and REF_S0_BF16_JSONL.exists():
        cs_b = json.loads(REF_S0_BF16_CACHE.read_text())
        sa_b = audit_semantic_records(cle.read_jsonl(REF_S0_BF16_JSONL))
        ref_s0_bf16 = _build_seed_metrics_row("s0_bf16_1144341", cs_b, sa_b)

    metric_keys = [
        "test_acc",
        "local_uptake_semantic",
        "local_uptake_zero",
        "local_uptake_mean_step",
        "faithful_e2e_rate",
        "oce_rate",
        "bypass_rate",
        "collapse_rate",
        "other_drift_rate",
        "pos_control_match_rate",
    ]
    rows_all_fp16 = [per_seed_fp16["s0"], per_seed_fp16["s1"], per_seed_fp16["s2"]]
    agg_fp16 = {k: _mean_std([r[k] for r in rows_all_fp16]) for k in metric_keys}

    agg_mixed = None
    if ref_s0_bf16 is not None:
        rows_mixed = [ref_s0_bf16, per_seed_fp16["s1"], per_seed_fp16["s2"]]
        agg_mixed = {k: _mean_std([r[k] for r in rows_mixed]) for k in metric_keys}

    payload = {
        "per_seed_fp16": per_seed_fp16,
        "ref_s0_bf16_1144341": ref_s0_bf16,
        "aggregate_all_fp16_ddof1": agg_fp16,
        "aggregate_s0_bf16_s1s2_fp16_ddof1": agg_mixed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    cle.atomic_write_text(out_dir / "summary_3seed_semantic_edit.json", json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)
    return payload


def run_seed(args: argparse.Namespace) -> None:
    import torch
    from scripts import causal_latent_eval as cle

    seed = int(args.seed)
    run_dir = Path(f"outputs/m3_route_b_10ep_s{seed}")
    metrics_p = run_dir / "metrics_gsm8k.json"
    if not metrics_p.exists():
        raise FileNotFoundError(f"Missing {metrics_p}")
    m_ref = json.loads(metrics_p.read_text())
    expected_acc = float(m_ref["answer_accuracy"])

    out_dir = Path(args.out_dir)
    seed_dir = out_dir / f"s{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for FP16 V100 semantic_edit run")
    dtype = torch.float16
    gpu_info = cle.query_gpu_info()
    try:
        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception as exc:
        gpu_uuid = f"unavailable:{exc}"

    print(f"[semantic_v100] Namespace={args}", flush=True)
    print(
        f"[semantic_v100] job_id={os.environ.get('SLURM_JOB_ID', 'local')} host={gpu_info['hostname']} "
        f"gpu={gpu_info['gpu_name']} cap={gpu_info['cuda_capability']} uuid={gpu_uuid} "
        f"dtype={dtype} seed={seed} run_dir={run_dir} seed_dir={seed_dir}",
        flush=True,
    )

    spec = dict(cle.MODEL_REGISTRY["gsm8k_route_b"])
    spec["run_dir"] = str(run_dir)
    spec["expected_acc"] = expected_acc
    spec["alt_expected_acc"] = 0.41546626231993933 if seed == 0 else None

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    adapter = cle.RouteBAdapter("gsm8k_route_b", spec, args.model_name, device=device, dtype=dtype)
    try:
        cache_summary = None
        if args.mode in ("cache", "all"):
            cache_summary = cle.run_cache_mode(
                adapter,
                seed_dir,
                max_n=args.n,
                reconcile_tol_pp=1.0,
                compute_val_means=True,
            )
            if not cache_summary["reconciliation_passed"]:
                print(
                    f"[semantic_v100] WARNING: reconciliation diff > 1.0pp on s{seed}: "
                    f"got {cache_summary['test_acc']*100:.2f}% vs expected {expected_acc*100:.2f}%",
                    flush=True,
                )

        sem_summary = None
        sem_audit = None
        if args.mode in ("semantic", "all"):
            sem_summary = cle.run_semantic_mode(adapter, seed_dir, max_n=args.n)
            sem_rows = cle.read_jsonl(seed_dir / "gsm8k_route_b_semantic.jsonl")
            sem_audit = audit_semantic_records(sem_rows)
            cache_rows = cle.read_jsonl(seed_dir / "gsm8k_route_b_cache_test.jsonl")
            cache_by_idx = {int(r["idx"]): r for r in cache_rows}
            traces_txt = format_verbatim_traces(f"s{seed}_fp16", sem_rows, cache_by_idx)
            cle.atomic_write_text(seed_dir / f"verbatim_traces_s{seed}.txt", traces_txt)
            print(traces_txt, flush=True)

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        fin_check = check_tensor_finiteness(seed_dir)

        s0_recon = None
        if seed == 0 and sem_audit is not None and REF_S0_BF16_JSONL.exists() and REF_S0_BF16_CACHE.exists():
            ref_c = json.loads(REF_S0_BF16_CACHE.read_text())
            ref_a = audit_semantic_records(cle.read_jsonl(REF_S0_BF16_JSONL))
            cur_c = cache_summary or json.loads((seed_dir / "gsm8k_route_b_cache_summary.json").read_text())
            s0_recon = {
                "ref_bf16_1144341": _build_seed_metrics_row("s0_bf16_1144341", ref_c, ref_a),
                "cur_fp16_s0": _build_seed_metrics_row("s0_fp16", cur_c, sem_audit),
                "diff_test_acc_pp": (cur_c["test_acc"] - ref_c["test_acc"]) * 100.0,
                "diff_faithful_e2e_pp": (sem_audit["semantic_faithful_rate"] - ref_a["semantic_faithful_rate"]) * 100.0,
                "diff_local_uptake_pp": (
                    sem_audit["local_operand_uptake_all_eligible"]["semantic_edit"]
                    - ref_a["local_operand_uptake_all_eligible"]["semantic_edit"]
                ) * 100.0,
                "diff_pos_control_pp": (sem_audit["pos_control_match_rate_all"] - ref_a["pos_control_match_rate_all"]) * 100.0,
                "diff_oce_pp": (sem_audit["semantic_oce_rate"] - ref_a["semantic_oce_rate"]) * 100.0,
            }

        meta = {
            "seed": seed,
            "mode": args.mode,
            "run_dir": str(run_dir),
            "expected_acc_from_metrics_gsm8k": expected_acc,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "cmdline": " ".join(sys.argv),
            "namespace": vars(args),
            **gpu_info,
            "gpu_uuid": gpu_uuid,
            "dtype": str(dtype),
            "peak_vram_mb": peak_vram_mb,
            "total_wall_sec": time.perf_counter() - t0,
            "finiteness": fin_check,
            "cache_summary_reconciled": cache_summary["reconciliation_passed"] if cache_summary else None,
            "semantic_audit": sem_audit,
            "s0_vs_bf16_1144341": s0_recon,
            "note_cot_verified_crosscheck": (
                "Inside cache_summary.json, cot_verified_split_crosscheck always compares against s0; ignore for s1/s2."
                if seed != 0
                else None
            ),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        cle.atomic_write_text(seed_dir / f"audit_meta_s{seed}_{args.mode}.json", json.dumps(meta, indent=2))
        print(f"[semantic_v100] DONE s{seed}: wall={meta['total_wall_sec']:.1f}s peak_vram={peak_vram_mb:.1f}MB", flush=True)
        if sem_audit is not None:
            print(f"[semantic_v100] s{seed} audit={json.dumps(sem_audit)}", flush=True)
        if s0_recon is not None:
            print(f"[semantic_v100] s0 vs BF16 1144341={json.dumps(s0_recon)}", flush=True)
    finally:
        adapter.cleanup()


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone FP16 V100 semantic_edit runner for Route B s0/s1/s2")
    p.add_argument("--mode", choices=["cache", "semantic", "all", "summarize"], required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--n", type=int, default=None)
    args = p.parse_args()

    if args.mode == "summarize":
        summarize_3seeds(Path(args.out_dir))
    else:
        run_seed(args)


if __name__ == "__main__":
    main()
