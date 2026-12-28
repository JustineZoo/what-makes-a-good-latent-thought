#!/usr/bin/env python3
"""Read-only single-device bs=1 latency & KV benchmark for M3 ProntoQA & ProsQA 15-ep checkpoints.

Times all 8 methods x 3 seeds (24 checkpoints) for a single logic dataset
(`prontoqa` or `prosqa`) sequentially on one physical GPU (intended: full A100
80GB PCIe BF16 matching `m3_gsm8k_bs1_a100_matched`), reusing the exact helper
functions from `scripts.bench_m3_bs1_matched` and identical n=200 test prefix.

Writes only to --out-json and --out-txt; never modifies existing files or checkpoints.
"""
from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path
from typing import Dict, Mapping, Tuple

import torch

from dlm.eval.eval_phase2_suite import benchmark_bs1_latency, load_splits_for_dataset
from scripts.bench_m3_bs1_matched import (
    DEFAULT_MODEL,
    _atomic_write_text,
    _bench_baseline_bs1,
    _bench_codi_bs1,
    _bench_colar_bs1,
    _bench_mtp_bs1,
    _cleanup,
    _mean_std,
    _query_gpu_name,
)


def _logic_model_specs(dataset: str, prefix: str | None = None) -> Tuple[Tuple[str, str, str], ...]:
    pfx = prefix or ("m3_prontoqa_v2" if dataset.lower() == "prontoqa" else "m3_prosqa")
    return (
        (f"{pfx}_cot_15ep", "baseline_cot", f"outputs/{pfx}_cot_15ep_s{{}}"),
        (f"{pfx}_nocot_15ep", "baseline_nocot", f"outputs/{pfx}_nocot_15ep_s{{}}"),
        (f"{pfx}_rb_gen_15ep", "codec_gen", f"outputs/{pfx}_rb_gen_15ep_s{{}}"),
        (f"{pfx}_rap_gen_15ep", "codec_gen", f"outputs/{pfx}_rap_gen_15ep_s{{}}"),
        (f"m3_{dataset.lower()}_codi_faithful_k6_15ep", "codi", f"outputs/m3_{dataset.lower()}_codi_faithful_k6_15ep_s{{}}"),
        (f"{pfx}_mtp_c5_15ep", "mtp", f"outputs/{pfx}_mtp_c5_15ep_s{{}}"),
        (f"{pfx}_colar_ca_b12_4_15ep", "colar", f"outputs/{pfx}_colar_ca_b12_4_15ep_s{{}}"),
        (f"{pfx}_colar7_15ep", "colar", f"outputs/{pfx}_colar7_15ep_s{{}}"),
    )


def _bench_codec_gen_only_bs1(
    run_dir: Path,
    examples,
    model_name: str,
    device: torch.device,
    dtype,
) -> Dict[str, float]:
    from scripts.eval_verifier_risk_coverage import load_route_b_model

    model, cfg = load_route_b_model(run_dir, model_name, device=device, dtype=dtype)
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))
    out = benchmark_bs1_latency(model, examples, is_mtp=False, max_n_latent_forward=max_lat_fwd)
    del model
    _cleanup(device)
    return out


def format_report(report: Mapping[str, object], specs: Tuple[Tuple[str, str, str], ...]) -> str:
    meta = report["meta"]
    ds = str(report["dataset"])
    cot_key = specs[0][0]
    lines = [
        "=" * 118,
        f" Matched Single-Device bs=1 Latency & KV Benchmark ({ds} — 8 M3 15-ep Models x 3 Seeds = 24 Checkpoints)",
        "=" * 118,
        f"Host: {meta['hostname']} | GPU: {meta['gpu_name']} | Cap: {meta['cuda_capability']} | Dtype: {meta['dtype']} | n_samples={meta['n_samples']}",
        f"PyTorch: {meta['torch_version']} | Transformers: {meta['transformers_version']} | PEFT: {meta['peft_version']} | Total wall: {meta['total_wall_sec']:.1f}s",
        "",
        f"{'Method':<32s} | {'Mean±Std ms/ex':>16s} | {'s0 / s1 / s2 (ms)':>25s} | {'KV (KB)':>14s} | {'Speedup vs CoT':>14s}",
        "-" * 118,
    ]
    cot_ms = float(report["summary"][cot_key]["ms_per_sample"]["mean"])
    for key, _, _ in specs:
        sm = report["summary"][key]
        ps = report["per_seed"][key]
        s_str = f"{ps['s0']['ms_per_sample']:6.1f} / {ps['s1']['ms_per_sample']:6.1f} / {ps['s2']['ms_per_sample']:6.1f}"
        ms_s = f"{sm['ms_per_sample']['mean']:6.2f} ± {sm['ms_per_sample']['std']:5.2f}"
        kv_s = f"{sm['mean_kv_kb']['mean']:6.1f} ± {sm['mean_kv_kb']['std']:4.1f}"
        sp = cot_ms / max(float(sm["ms_per_sample"]["mean"]), 1e-9)
        lines.append(f"{key:<32s} | {ms_s:>16s} | {s_str:>25s} | {kv_s:>14s} | {sp:13.2f}×")
    lines.append("=" * 118)
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Matched single-GPU bs=1 benchmark for M3 logic 15-ep checkpoints.")
    p.add_argument("--dataset", choices=["prontoqa", "prosqa"], required=True)
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--n-samples", type=int, default=200)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--require-a100-bf16", action="store_true")
    p.add_argument("--out-json", default=None)
    p.add_argument("--prefix", default=None, help="Run-dir/output prefix (default: m3_<dataset>)")
    p.add_argument("--out-txt", default=None)
    p.add_argument("--exclude-codi", action="store_true", help="Time the complete non-CODI panel alone")
    args = p.parse_args()
    print(args, flush=True)

    import peft
    import transformers

    pfx = args.prefix or ("m3_prontoqa_v2" if args.dataset == "prontoqa" else "m3_prosqa")
    out_json = Path(args.out_json or f"outputs/{pfx}_bs1_a100_matched.json")
    out_txt = Path(args.out_txt or f"outputs/{pfx}_bs1_a100_matched.txt")
    specs = _logic_model_specs(args.dataset, prefix=args.prefix)

    if args.exclude_codi:
        specs = tuple(row for row in specs if row[1] != "codi")
        if not args.out_json or not args.out_txt:
            raise ValueError("A restricted panel requires separate output files")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    use_bf16 = device.type == "cuda" and cap[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    gpu_name = _query_gpu_name()
    hostname = socket.gethostname()

    if args.require_a100_bf16 and (not use_bf16 or "A100" not in gpu_name):
        raise RuntimeError(f"Expected A100 BF16, got host={hostname} gpu={gpu_name} cap={cap} dtype={dtype}")

    print(
        f"[logic-bs1-matched:{args.dataset}] host={hostname} gpu={gpu_name} cap={cap} dtype={dtype} n_samples={args.n_samples}",
        flush=True,
    )

    test_200 = list(load_splits_for_dataset(args.dataset)["test"][: args.n_samples])
    if len(test_200) != args.n_samples:
        raise RuntimeError(f"Expected {args.n_samples} {args.dataset} test examples, got {len(test_200)}")

    t_all = time.perf_counter()
    per_seed: Dict[str, Dict[str, Dict[str, float]]] = {}
    for meth_key, kind, pat in specs:
        per_seed[meth_key] = {}
        for s in args.seeds:
            rd = Path(pat.format(s))
            s_tag = f"s{s}"
            print(f"[logic-bs1-matched:{args.dataset}] Running {meth_key} {s_tag} ({rd})...", flush=True)
            if kind == "baseline_cot":
                res = _bench_baseline_bs1(rd, "cot", test_200, args.model_name, device, dtype)
            elif kind == "baseline_nocot":
                res = _bench_baseline_bs1(rd, "no_cot", test_200, args.model_name, device, dtype)
            elif kind == "codec_gen":
                res = _bench_codec_gen_only_bs1(rd, test_200, args.model_name, device, dtype)
            elif kind == "colar":
                res = _bench_colar_bs1(rd, test_200, args.model_name, device, dtype)
            elif kind == "mtp":
                res = _bench_mtp_bs1(rd, test_200, args.model_name, device, dtype)
            elif kind == "codi":
                res = _bench_codi_bs1(rd, test_200, args.model_name, device, dtype)
            else:
                raise ValueError(f"Unknown loader kind: {kind}")
            per_seed[meth_key][s_tag] = res
            print(
                f"  -> {meth_key} {s_tag}: {res['ms_per_sample']:.2f} ms/ex | KV={res['mean_kv_kb']:.1f} KB | VRAM={res['peak_vram_mb']:.0f} MB",
                flush=True,
            )

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for key, seed_map in per_seed.items():
        first = next(iter(seed_map.values()))
        summary[key] = {
            mk: _mean_std([float(seed_map[sk][mk]) for sk in seed_map])
            for mk in first.keys()
            if mk != "n_samples"
        }

    total_wall = time.perf_counter() - t_all
    report = {
        "dataset": f"{args.dataset}_test",
        "meta": {
            "hostname": hostname,
            "gpu_name": gpu_name,
            "cuda_capability": list(cap),
            "device": str(device),
            "dtype": str(dtype),
            "model_name": args.model_name,
            "n_samples": args.n_samples,
            "seeds": list(args.seeds),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "peft_version": peft.__version__,
            "total_wall_sec": total_wall,
        },
        "per_seed": per_seed,
        "summary": summary,
    }
    _atomic_write_text(out_json, json.dumps(report, indent=2))
    txt = format_report(report, specs)
    _atomic_write_text(out_txt, txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
