"""Unified evaluation & Pareto frontier aggregator for Rank 4 compute_aware ablations (s0, 3 epochs)."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

PARETO_VARIANTS: List[Tuple[str, str, Optional[str]]] = [
    ("CA 8/8 (s0, sym)", "ca_gen_b8_8_s0", "ca_codec_b8_8_s0"),
    ("CA 8/3 (s0, fine)", "ca_gen_b8_3_s0", "ca_codec_b8_3_s0"),
    ("CA 16/5 (s0, aggr)", "ca_gen_b16_5_s0", "ca_codec_b16_5_s0"),
]

REFERENCE_BASELINES: List[Tuple[str, str, Optional[str]]] = [
    ("Route B 12/4 (s0, ref)", "m2_compute_aware_gen_b12_4_s0", "m2_compute_aware_b12_4_s0"),
    ("CoLaR c=4 (s0, ref)", "m2_colar_7mod_c4_s0", None),
    ("CoLaR c=5 (s0, ref)", "m2_colar_7mod_c5_s0", None),
    ("CODI k=6 (s0, ref)", "m2_codi_k6_3ep_s0", None),
]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _read_json(path: Path) -> Optional[Dict[str, object]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _fmt_pct(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "—"
    return f"{float(val) * 100.0:.{decimals}f}%"


def _fmt_num(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{decimals}f}"


def _extract_chunk_roles_and_stop(diag: Optional[Dict[str, object]]) -> Tuple[Optional[Dict[str, object]], Optional[Dict[str, object]]]:
    if not diag:
        return None, None
    p1 = diag.get("part1_chunk_tf_vs_fr") or {}
    chunk_roles: Dict[str, object] = {}
    for role in ("expr", "res", "fallback"):
        block = p1.get(role) if isinstance(p1, dict) else None
        if isinstance(block, dict) and isinstance(block.get("overall"), dict):
            ov = block["overall"]
            chunk_roles[role] = {
                "n": ov.get("n"),
                "ceiling_tok_acc": ov.get("ceiling_tok_acc"),
                "tf_tok_acc": ov.get("tf_tok_acc"),
                "tf_val_acc": ov.get("tf_val_acc"),
                "fr_present_n": ov.get("fr_present_n"),
                "fr_present_tok_acc": ov.get("fr_present_tok_acc"),
                "fr_prefix_clean_n": ov.get("fr_prefix_clean_n"),
                "fr_prefix_clean_tok_acc": ov.get("fr_prefix_clean_tok_acc"),
                "fr_prefix_clean_val_acc": ov.get("fr_prefix_clean_val_acc"),
            }
    p3 = diag.get("part3_stop_horizon")
    stop_horizon: Optional[Dict[str, object]] = None
    if isinstance(p3, dict):
        exact = p3.get("exact") or {}
        early = p3.get("too_early") or {}
        late = p3.get("too_late") or {}
        stop_horizon = {
            "n_problems": p3.get("n_problems"),
            "mean_n_gold_latents": p3.get("mean_n_gold_latents"),
            "mean_n_pred_latents": p3.get("mean_n_pred_latents"),
            "mean_delta": p3.get("mean_delta"),
            "exact_count": exact.get("count"),
            "exact_rate": exact.get("fraction"),
            "exact_e2e_acc": exact.get("e2e_answer_acc"),
            "early_count": early.get("count"),
            "early_rate": early.get("fraction"),
            "early_e2e_acc": early.get("e2e_answer_acc"),
            "late_count": late.get("count"),
            "late_rate": late.get("fraction"),
            "late_e2e_acc": late.get("e2e_answer_acc"),
            "hit_max_cap_count": p3.get("hit_max_cap_count"),
        }
    return (chunk_roles or None), stop_horizon


def extract_pareto_row(
    label: str,
    gen_dir: Path,
    codec_dir: Optional[Path] = None,
    diag_report: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Assemble standardized Pareto + efficiency + breakdown metrics for one checkpoint."""
    metrics = _read_json(gen_dir / "metrics_gsm8k.json")
    ood = _read_json(gen_dir / "metrics_ood.json")
    eff = _read_json(gen_dir / "efficiency_bs1.json") or _read_json(gen_dir / "efficiency_gsm8k.json")
    codec_m = _read_json(codec_dir / "codec_metrics.json") if codec_dir is not None else None
    probe_m = _read_json(gen_dir / "probe_decomposition.json")
    diag = diag_report or _read_json(gen_dir / "chunk_role_stop_diag.json")

    recon_ceiling = None
    recon_dev_ceiling = None
    gold_n_latents = None
    if codec_m:
        tc = codec_m.get("test_ceiling") or {}
        dc = codec_m.get("dev_ceiling") or {}
        recon_ceiling = tc.get("step_exact_accuracy")
        recon_dev_ceiling = dc.get("step_exact_accuracy")
        gold_n_latents = tc.get("mean_gold_latents")
    elif probe_m and isinstance(probe_m.get("reconstruction_ceiling"), dict):
        recon_ceiling = probe_m["reconstruction_ceiling"].get("step_exact_accuracy")

    tf_step = None
    fr_step = None
    step_full_decod = None
    prob_all_steps = None
    valid_step = None
    if metrics:
        tf_blk = metrics.get("teacher_forced_trace")
        fr_blk = metrics.get("codec_decoded_trace")
        dec_blk = metrics.get("decodability")
        if isinstance(tf_blk, dict):
            tf_step = tf_blk.get("step_exact_accuracy")
        if isinstance(fr_blk, dict):
            fr_step = fr_blk.get("step_exact_accuracy")
        if isinstance(dec_blk, dict):
            step_full_decod = dec_blk.get("full_step_decodability")
            prob_all_steps = dec_blk.get("problem_full_step_decodability")
            valid_step = dec_blk.get("valid_step_rate")

    if probe_m:
        if tf_step is None and isinstance(probe_m.get("teacher_forced"), dict):
            tf_step = probe_m["teacher_forced"].get("step_exact_accuracy")
        if fr_step is None and isinstance(probe_m.get("free_running"), dict):
            fr_step = probe_m["free_running"].get("step_exact_accuracy")
        fr_dec = probe_m.get("free_running_decodability")
        if isinstance(fr_dec, dict):
            if step_full_decod is None:
                step_full_decod = fr_dec.get("full_step_decodability")
            if prob_all_steps is None:
                prob_all_steps = fr_dec.get("problem_full_step_decodability")
            if valid_step is None:
                valid_step = fr_dec.get("valid_step_rate")

    chunk_roles, stop_horizon = _extract_chunk_roles_and_stop(diag)

    return {
        "label": label,
        "gen_dir": str(gen_dir),
        "codec_dir": str(codec_dir) if codec_dir is not None else None,
        "present": metrics is not None,
        "e2e_ans": metrics.get("answer_accuracy") if metrics else None,
        "recon_ceiling": recon_ceiling,
        "recon_dev_ceiling": recon_dev_ceiling,
        "gold_n_latents": gold_n_latents,
        "tf_step": tf_step,
        "fr_step": fr_step,
        "step_full_decod": step_full_decod,
        "prob_all_steps": prob_all_steps,
        "valid_step": valid_step,
        "mean_n_latent": metrics.get("mean_n_latent_forward") if metrics else None,
        "svamp": (ood.get("svamp") or {}).get("answer_accuracy") if ood else None,
        "gsm_hard": (ood.get("gsm_hard") or {}).get("answer_accuracy") if ood else None,
        "multiarith": (ood.get("multiarith") or {}).get("answer_accuracy") if ood else None,
        "gsm_symbolic": (ood.get("gsm_symbolic") or {}).get("answer_accuracy") if ood else None,
        "bs1_ms_per_sample": eff.get("ms_per_sample") if eff else None,
        "bs1_kv_kb": eff.get("mean_kv_kb") if eff else None,
        "bs1_kv_tokens": eff.get("mean_kv_tokens") if eff else None,
        "bs1_mean_steps": eff.get("mean_steps") if eff else None,
        "batch_kv_kb": metrics.get("mean_kv_kb") if metrics else None,
        "batch_kv_tokens": metrics.get("mean_kv_tokens") if metrics else None,
        "chunk_roles": chunk_roles,
        "stop_horizon": stop_horizon,
    }


def format_pareto_summary(rows: Sequence[Dict[str, object]]) -> str:
    """Render a side-by-side Pareto frontier table and chunk-role/stop-horizon breakdown."""
    has_gsym = any(r.get("gsm_symbolic") is not None for r in rows)
    gsym_hdr = f" | {'GSM-Sym':>7}" if has_gsym else ""
    lines: List[str] = [
        "============================================================================================================================================",
        " Rank 4: Compute-Aware Ablation & Pareto Frontier Summary (Llama-3.2-1B-Instruct, GSM8K-Aug, s0, 3 epochs, 7-mod LoRA)",
        "============================================================================================================================================",
        (
            f"{'System':<24} | {'E2E':>7} | {'Ceil':>7} | {'TF':>7} | {'FR':>7} | {'StepFull':>8} | "
            f"{'ProbAll':>7} | {'Valid':>7} | {'#L':>5} | {'SVAMP':>7} | {'GSM-H':>7} | {'MultiA':>7}{gsym_hdr} | "
            f"{'bs1 ms':>7} | {'bs1 KV (KB / tok)':>18}"
        ),
        "-" * (140 + (10 if has_gsym else 0)),
    ]
    for r in rows:
        kv_kb = r.get("bs1_kv_kb")
        kv_tok = r.get("bs1_kv_tokens")
        kv_str = f"{kv_kb:.1f} / {kv_tok:.1f}" if kv_kb is not None and kv_tok is not None else "—"
        gsym_col = f" | {_fmt_pct(r.get('gsm_symbolic')):>7}" if has_gsym else ""
        lines.append(
            f"{str(r['label']):<24} | "
            f"{_fmt_pct(r.get('e2e_ans')):>7} | "
            f"{_fmt_pct(r.get('recon_ceiling')):>7} | "
            f"{_fmt_pct(r.get('tf_step')):>7} | "
            f"{_fmt_pct(r.get('fr_step')):>7} | "
            f"{_fmt_pct(r.get('step_full_decod')):>8} | "
            f"{_fmt_pct(r.get('prob_all_steps')):>7} | "
            f"{_fmt_pct(r.get('valid_step')):>7} | "
            f"{_fmt_num(r.get('mean_n_latent')):>5} | "
            f"{_fmt_pct(r.get('svamp')):>7} | "
            f"{_fmt_pct(r.get('gsm_hard')):>7} | "
            f"{_fmt_pct(r.get('multiarith')):>7}{gsym_col} | "
            f"{_fmt_num(r.get('bs1_ms_per_sample'), 1):>7} | "
            f"{kv_str:>18}"
        )

    diag_rows = [r for r in rows if r.get("chunk_roles") or r.get("stop_horizon")]
    if diag_rows:
        lines.extend(
            [
                "",
                "--- Chunk-Role (Expr vs Res) & Stop-Horizon (#L_pred vs #L_gold) Breakdown (GSM8K-Aug Test, n=1,319) ---",
                (
                    f"{'System':<24} | {'Expr n':>6} | {'Expr TF':>7} | {'Expr FRc':>8} | "
                    f"{'Res n':>6} | {'Res TF':>7} | {'Res FRc':>8} | "
                    f"{'#Lg/#Lp':>11} | {'Exact':>7} | {'Early':>7} | {'Late':>7} | {'Cap':>3}"
                ),
                "-" * 140,
            ]
        )
        for r in diag_rows:
            cr = r.get("chunk_roles") or {}
            expr = cr.get("expr") or {}
            res = cr.get("res") or {}
            sh = r.get("stop_horizon") or {}
            lg = sh.get("mean_n_gold_latents")
            lp = sh.get("mean_n_pred_latents")
            l_str = f"{lg:.2f}/{lp:.2f}" if lg is not None and lp is not None else "—"
            lines.append(
                f"{str(r['label']):<24} | "
                f"{str(expr.get('n') or '—'):>6} | "
                f"{_fmt_pct(expr.get('tf_tok_acc')):>7} | "
                f"{_fmt_pct(expr.get('fr_prefix_clean_tok_acc')):>8} | "
                f"{str(res.get('n') or '—'):>6} | "
                f"{_fmt_pct(res.get('tf_tok_acc')):>7} | "
                f"{_fmt_pct(res.get('fr_prefix_clean_tok_acc')):>8} | "
                f"{l_str:>11} | "
                f"{_fmt_pct(sh.get('exact_rate')):>7} | "
                f"{_fmt_pct(sh.get('early_rate')):>7} | "
                f"{_fmt_pct(sh.get('late_rate')):>7} | "
                f"{str(sh.get('hit_max_cap_count') if sh.get('hit_max_cap_count') is not None else '—'):>3}"
            )
    return "\n".join(lines) + "\n"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified evaluation and Pareto table for compute_aware ablations")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--outputs-root", default="outputs")
    p.add_argument("--eval-bs1", action="store_true", help="Benchmark unified bs=1 latency/KV on all 3 CA variants")
    p.add_argument("--run-missing-eval", action="store_true", help="Run GSM8K/OOD eval if metrics JSONs are missing")
    p.add_argument("--run-diag", action="store_true", help="Run chunk-role & stop-horizon diagnostic (skip_surprisal=True)")
    p.add_argument("--diag-ref-route-b", action="store_true", help="Also run read-only diagnostic on m2_compute_aware_gen_b12_4_s0")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-json", default="outputs/compute_aware_pareto_s0.json")
    p.add_argument("--out-txt", default="outputs/compute_aware_pareto_s0.txt")
    return p


def main(argv=None) -> None:
    args = build_argparser().parse_args(argv)
    out_root = Path(args.outputs_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32

    if args.run_missing_eval:
        from scripts.refresh_affected_evals import refresh_stage2_gen

        for _, gen_name, _ in PARETO_VARIANTS:
            g_dir = out_root / gen_name
            if not (g_dir / "metrics_gsm8k.json").exists() or not (g_dir / "metrics_ood.json").exists():
                refresh_stage2_gen(g_dir, device=device, base_dtype=dtype, model_name=args.model_name, include_ood=True)

    if args.eval_bs1:
        from scripts.eval_m3_efficiency_ood import eval_codec_gen_dir

        splits_cache: Dict[str, dict] = {}
        for _, gen_name, _ in PARETO_VARIANTS:
            eval_codec_gen_dir(out_root / gen_name, splits_cache, device=device, dtype=dtype, model_name=args.model_name)

    diag_cache: Dict[str, Dict[str, object]] = {}
    if args.run_diag:
        from scripts.diagnose_route_b_12_4 import format_human_report, run_diagnostic

        for _, gen_name, _ in PARETO_VARIANTS:
            g_dir = out_root / gen_name
            if not (g_dir / "colar_codec_gen_final.pt").exists():
                print(f"[skip diag] missing {g_dir / 'colar_codec_gen_final.pt'}")
                continue
            rep = run_diagnostic(
                run_dir=g_dir,
                model_name=args.model_name,
                batch_size=args.batch_size,
                device=device,
                dtype=dtype,
                skip_surprisal=True,
            )
            _atomic_write_text(g_dir / "chunk_role_stop_diag.json", json.dumps(rep, indent=2))
            _atomic_write_text(g_dir / "chunk_role_stop_diag.txt", format_human_report(rep) + "\n")
            diag_cache[gen_name] = rep
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if args.diag_ref_route_b:
            ref_dir = out_root / "m2_compute_aware_gen_b12_4_s0"
            if (ref_dir / "colar_codec_gen_final.pt").exists():
                # Read-only diagnostic: never write inside m2_compute_aware_* directories.
                diag_cache["m2_compute_aware_gen_b12_4_s0"] = run_diagnostic(
                    run_dir=ref_dir,
                    model_name=args.model_name,
                    batch_size=args.batch_size,
                    device=device,
                    dtype=dtype,
                    skip_surprisal=True,
                )
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    rows: List[Dict[str, object]] = []
    for label, gen_name, codec_name in PARETO_VARIANTS + REFERENCE_BASELINES:
        g_dir = out_root / gen_name
        c_dir = (out_root / codec_name) if codec_name is not None else None
        rows.append(extract_pareto_row(label, g_dir, c_dir, diag_report=diag_cache.get(gen_name)))

    summary_txt = format_pareto_summary(rows)
    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "dtype": str(dtype),
        "rows": rows,
    }
    _atomic_write_text(Path(args.out_json), json.dumps(payload, indent=2))
    _atomic_write_text(Path(args.out_txt), summary_txt)
    print(summary_txt, flush=True)


if __name__ == "__main__":
    main()
