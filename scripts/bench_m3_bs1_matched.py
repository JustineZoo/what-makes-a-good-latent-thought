#!/usr/bin/env python3
"""Read-only single-device bs=1 latency & KV benchmark across all 24 M3 GSM8K-Aug 10-ep checkpoints.

Times all 8 methods x 3 seeds (24 checkpoints) sequentially on one physical GPU
(intended: full A100 80GB BF16) using the exact repo benchmark functions and
the identical n=200 GSM8K-Aug Test prefix. Also times Route B's optional
Stage-1 frozen-decoder + symbolic arithmetic check pass so Verify-Then-Fallback
cascade speedups are measured rather than estimated.

Writes only to --out-json and --out-txt; never modifies existing files or checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import torch

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.eval.eval_phase2_suite import benchmark_bs1_latency
from dlm.eval.gsm8k_metrics import extract_steps, nums_equal, safe_eval_expr
from dlm.train.train_codi import benchmark_codi_bs1_latency, build_codi_model
from dlm.train.train_phase2_colar import build_colar_model
from dlm.train.train_phase2_token_mtp import build_token_mtp_model, compute_kv_cache_kb

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"

MODEL_SPECS: Tuple[Tuple[str, str, str], ...] = (
    # (method_key, loader_kind, dir_pattern)
    ("m3_cot_10ep", "baseline_cot", "outputs/m3_cot_10ep_s{}"),
    ("m3_nocot_10ep", "baseline_nocot", "outputs/m3_nocot_10ep_s{}"),
    ("m3_route_b_10ep", "codec_gen", "outputs/m3_route_b_10ep_s{}"),
    ("m3_codi_k6_10ep", "codi", "outputs/m3_codi_k6_10ep_s{}"),
    ("m3_mtp_c5_10ep", "mtp", "outputs/m3_mtp_c5_10ep_s{}"),
    ("m3_colar_ca_b12_4_10ep", "colar", "outputs/m3_colar_ca_b12_4_10ep_s{}"),
    ("m3_colar7_c4_10ep", "colar", "outputs/m3_colar7_c4_10ep_s{}"),
    ("m3_colar7_10ep", "colar", "outputs/m3_colar7_10ep_s{}"),
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0}
    mean = sum(vals) / n
    if n == 1:
        return {"mean": float(mean), "std": 0.0}
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return {"mean": float(mean), "std": float(math.sqrt(var))}


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _query_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[0] if lines else "none"
    except Exception:
        return "unavailable"


def _bench_baseline_bs1(
    run_dir: Path,
    mode: str,
    examples: Sequence[object],
    model_name: str,
    device: torch.device,
    dtype,
) -> Dict[str, float]:
    """Exact mirror of scripts.eval_m3_efficiency_ood.eval_baseline_dir bs=1 timing."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    max_gen = 160 if mode == "cot" else 32
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model = PeftModel.from_pretrained(base, str(run_dir / "ckpt_final")).to(device)
    model.eval()
    model.config.use_cache = True
    orig_side = tok.padding_side
    tok.padding_side = "left"

    try:
        with torch.no_grad():
            for ex in examples[:2]:
                enc = tok([ex.prompt], return_tensors="pt", add_special_tokens=True).to(device)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                    model.generate(
                        **enc,
                        max_new_tokens=max_gen,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            kv_tot = 0
            pre_ans_kv_tot = 0
            for ex in examples:
                enc = tok([ex.prompt], return_tensors="pt", add_special_tokens=True).to(device)
                p_len = int(enc["input_ids"].shape[1])
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=max_gen,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                kv_tot += int(gen_ids.shape[1])
                gen_txt = tok.decode(gen_ids[0, p_len:], skip_special_tokens=True)
                if mode == "no_cot":
                    pre_txt = ""
                elif "####" in gen_txt:
                    pre_txt = gen_txt.split("####")[0] + "####"
                else:
                    pre_txt = gen_txt
                pre_ans_kv_tot += p_len + len(tok.encode(pre_txt, add_special_tokens=False))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
    finally:
        tok.padding_side = orig_side

    n = max(1, len(examples))
    mean_kv = kv_tot / n
    mean_pre_kv = pre_ans_kv_tot / n
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    out = {
        "n_samples": len(examples),
        "wall_clock_sec": elapsed,
        "ms_per_sample": (elapsed / n) * 1000.0,
        "mean_kv_tokens": mean_kv,
        "mean_kv_kb": compute_kv_cache_kb(model, mean_kv),
        "mean_pre_answer_kv_tokens": mean_pre_kv,
        "mean_pre_answer_kv_kb": compute_kv_cache_kb(model, mean_pre_kv),
        "peak_vram_mb": peak_mb,
    }
    del model, base
    _cleanup(device)
    return out


@torch.no_grad()
def _bench_route_b_verify_bs1(
    model,
    examples: Sequence[object],
    max_n_latent_forward: int = 64,
) -> Dict[str, float]:
    """Measure bs=1 Route B generation + frozen Stage-1 decode + symbolic arithmetic check."""
    model.eval()
    device = next(model.llm.parameters()).device

    def _run_one(q: str) -> Tuple[int, int, int, int]:
        _, n_fwd, z_seq, kv_cot = model.latent_generate(
            [q],
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=24,
            return_latent_info=True,
        )
        n_b = int(n_fwd[0, 0].item())
        kv_b = int(kv_cot[0].item())
        n_use = min(n_b, int(z_seq.shape[1]))
        dec_str = ""
        if n_use > 0:
            z_u = model.codec.unstandardize(z_seq[0, :n_use])
            pred_chunks, _ = model.codec.decode_chunk_ids_and_text(z_u, model.codec_tokenizer)
            ids_b = [tid for ch in pred_chunks for tid in ch]
            dec_str = model.codec_tokenizer.decode(ids_b, skip_special_tokens=True)
        steps = extract_steps(dec_str)
        n_valid = sum(1 for expr, _, val in steps if nums_equal(safe_eval_expr(expr), val))
        is_ok = 1 if (len(steps) > 0 and n_valid == len(steps)) else 0
        return n_b, kv_b, is_ok, len(steps)

    for ex in examples[:2]:
        _run_one(ex.question)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    steps_tot = kv_tot = acc_tot = parsed_tot = 0
    t0 = time.perf_counter()
    for ex in examples:
        n_b, kv_b, is_ok, n_st = _run_one(ex.question)
        steps_tot += n_b
        kv_tot += kv_b
        acc_tot += is_ok
        parsed_tot += n_st
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    n = max(1, len(examples))
    mean_kv = kv_tot / n
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    return {
        "n_samples": len(examples),
        "wall_clock_sec": elapsed,
        "ms_per_sample": (elapsed / n) * 1000.0,
        "mean_steps": steps_tot / n,
        "mean_kv_tokens": mean_kv,
        "mean_kv_kb": compute_kv_cache_kb(model.llm, mean_kv),
        "all_valid_rate_n200": acc_tot / n,
        "mean_parsed_steps_n200": parsed_tot / n,
        "peak_vram_mb": peak_mb,
    }


def _bench_codec_gen_bs1(
    run_dir: Path,
    examples: Sequence[object],
    model_name: str,
    device: torch.device,
    dtype,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    from scripts.eval_verifier_risk_coverage import load_route_b_model

    model, cfg = load_route_b_model(run_dir, model_name, device=device, dtype=dtype)
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))
    gen_only = benchmark_bs1_latency(model, examples, is_mtp=False, max_n_latent_forward=max_lat_fwd)
    with_verify = _bench_route_b_verify_bs1(model, examples, max_n_latent_forward=max_lat_fwd)
    del model
    _cleanup(device)
    return gen_only, with_verify


def _bench_colar_bs1(
    run_dir: Path,
    examples: Sequence[object],
    model_name: str,
    device: torch.device,
    dtype,
) -> Dict[str, float]:
    ck = torch.load(run_dir / "colar_final.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,v_proj")).split(",") if m.strip()]
    model = build_colar_model(
        model_name=model_name,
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
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 160 if int(cfg.get("c", 5)) == 1 else 64))
    out = benchmark_bs1_latency(model, examples, is_mtp=False, max_n_latent_forward=max_lat_fwd)
    del model
    _cleanup(device)
    return out


def _bench_mtp_bs1(
    run_dir: Path,
    examples: Sequence[object],
    model_name: str,
    device: torch.device,
    dtype,
) -> Dict[str, float]:
    ck = torch.load(run_dir / "mtp_final.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,v_proj")).split(",") if m.strip()]
    model = build_token_mtp_model(
        model_name=model_name,
        c=int(cfg["c"]),
        mtp_hidden=int(cfg.get("mtp_hidden", 1024)),
        lora_r=int(cfg.get("lora_r", 128)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        base_dtype=dtype,
        device=device,
        gradient_checkpointing=False,
        target_modules=mods,
    )
    model.load_state_dict(ck["state_dict"], strict=False)
    out = benchmark_bs1_latency(model, examples, is_mtp=True)
    del model
    _cleanup(device)
    return out


def _bench_codi_bs1(
    run_dir: Path,
    examples: Sequence[object],
    model_name: str,
    device: torch.device,
    dtype,
) -> Dict[str, float]:
    ck = torch.load(run_dir / "codi_final.pt", map_location="cpu", weights_only=False)
    cfg = dict(ck.get("cfg", {}))
    mods = [
        m.strip()
        for m in str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")).split(",")
        if m.strip()
    ]
    model = build_codi_model(
        model_name=model_name,
        n_latents=int(cfg.get("n_latents", 6)),
        student_weight=float(cfg.get("student_weight", 1.0)),
        teacher_weight=float(cfg.get("teacher_weight", 1.0)),
        kd_weight=float(cfg.get("kd_weight", 20.0)),
        use_proj=not bool(cfg.get("no_proj", False)),
        lora_r=int(cfg.get("lora_r", 128)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        base_dtype=dtype,
        device=device,
        gradient_checkpointing=False,
        target_modules=mods,
    )
    model.load_state_dict(ck["state_dict"], strict=False)
    out = benchmark_codi_bs1_latency(model, examples)
    del model
    _cleanup(device)
    return out


def format_report(report: Mapping[str, object]) -> str:
    meta = report["meta"]
    lines = [
        "=" * 118,
        " Matched Single-Device bs=1 Latency & KV Benchmark (All 8 M3 GSM8K-Aug 10-ep Models x 3 Seeds = 24 Checkpoints)",
        "=" * 118,
        f"Host: {meta['hostname']} | GPU: {meta['gpu_name']} | Cap: {meta['cuda_capability']} | Dtype: {meta['dtype']} | n_samples={meta['n_samples']}",
        f"PyTorch: {meta['torch_version']} | Transformers: {meta['transformers_version']} | PEFT: {meta['peft_version']} | Total wall: {meta['total_wall_sec']:.1f}s",
        "",
        f"{'Method':<28s} | {'Mean±Std ms/ex':>16s} | {'s0 / s1 / s2 (ms)':>25s} | {'KV (KB)':>14s} | {'Speedup vs CoT':>14s}",
        "-" * 118,
    ]
    cot_ms = float(report["summary"]["m3_cot_10ep"]["ms_per_sample"]["mean"])
    order = [k for k, _, _ in MODEL_SPECS] + ["m3_route_b_10ep_with_verify"]
    for key in order:
        sm = report["summary"][key]
        ps = report["per_seed"][key]
        s_str = f"{ps['s0']['ms_per_sample']:6.1f} / {ps['s1']['ms_per_sample']:6.1f} / {ps['s2']['ms_per_sample']:6.1f}"
        ms_s = f"{sm['ms_per_sample']['mean']:6.2f} ± {sm['ms_per_sample']['std']:5.2f}"
        kv_s = f"{sm['mean_kv_kb']['mean']:6.1f} ± {sm['mean_kv_kb']['std']:4.1f}"
        sp = cot_ms / max(float(sm["ms_per_sample"]["mean"]), 1e-9)
        lines.append(f"{key:<28s} | {ms_s:>16s} | {s_str:>25s} | {kv_s:>14s} | {sp:13.2f}×")

    lines.append("-" * 118)
    esc = float(meta["cascade_escalation_rate_eq100"])
    rb_only_ms = float(report["summary"]["m3_route_b_10ep"]["ms_per_sample"]["mean"])
    rb_ver_ms = float(report["summary"]["m3_route_b_10ep_with_verify"]["ms_per_sample"]["mean"])
    casc_no_ver = rb_only_ms + esc * cot_ms
    casc_with_ver = rb_ver_ms + esc * cot_ms
    lines.append(
        f"Verify-check overhead (n=200): {rb_ver_ms - rb_only_ms:+.2f} ms/ex ({rb_only_ms:.2f} -> {rb_ver_ms:.2f} ms/ex)"
    )
    lines.append(
        f"Cascade latency @ esc={esc*100:.2f}% (valid_frac==1.00): "
        f"no-verify={casc_no_ver:.2f} ms ({cot_ms/casc_no_ver:.2f}×) | "
        f"with-Stage1-verify={casc_with_ver:.2f} ms ({cot_ms/casc_with_ver:.2f}×)"
    )
    lines.append("=" * 118)
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Matched single-GPU bs=1 benchmark for all 24 M3 GSM8K-Aug 10-ep checkpoints.")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--n-samples", type=int, default=200)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--require-a100-bf16", action="store_true")
    p.add_argument("--out-json", default="outputs/m3_gsm8k_bs1_a100_matched.json")
    p.add_argument("--out-txt", default="outputs/m3_gsm8k_bs1_a100_matched.txt")
    args = p.parse_args()

    import peft
    import transformers

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    use_bf16 = device.type == "cuda" and cap[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    gpu_name = _query_gpu_name()
    hostname = socket.gethostname()

    if args.require_a100_bf16 and (not use_bf16 or "A100" not in gpu_name):
        raise RuntimeError(f"Expected A100 BF16, got host={hostname} gpu={gpu_name} cap={cap} dtype={dtype}")

    print(
        f"[bs1-matched] host={hostname} gpu={gpu_name} cap={cap} dtype={dtype} n_samples={args.n_samples}",
        flush=True,
    )

    test_200 = list(load_gsm8k_aug_splits(mode="cot", seed=0)["test"][: args.n_samples])
    if len(test_200) != args.n_samples:
        raise RuntimeError(f"Expected {args.n_samples} test examples, got {len(test_200)}")

    # Pull verified escalation rate for cascade summary if present
    esc_rate = 1.0 - 0.4660096032347738
    vfb_p = Path("outputs/cot_verified_flagged_split.json")
    if vfb_p.exists():
        vfb = json.loads(vfb_p.read_text())
        esc_rate = 1.0 - float(vfb["statistics"]["same_seed_paired"]["valid_frac_eq_1.00"]["summary_ddof1"]["coverage"]["mean"])

    t_all = time.perf_counter()
    per_seed: Dict[str, Dict[str, Dict[str, float]]] = {}
    for meth_key, kind, pat in MODEL_SPECS:
        per_seed[meth_key] = {}
        if kind == "codec_gen":
            per_seed[f"{meth_key}_with_verify"] = {}
        for s in args.seeds:
            rd = Path(pat.format(s))
            s_tag = f"s{s}"
            print(f"[bs1-matched] Running {meth_key} {s_tag} ({rd})...", flush=True)
            if kind == "baseline_cot":
                res = _bench_baseline_bs1(rd, "cot", test_200, args.model_name, device, dtype)
            elif kind == "baseline_nocot":
                res = _bench_baseline_bs1(rd, "no_cot", test_200, args.model_name, device, dtype)
            elif kind == "codec_gen":
                res, res_v = _bench_codec_gen_bs1(rd, test_200, args.model_name, device, dtype)
                per_seed[f"{meth_key}_with_verify"][s_tag] = res_v
                print(
                    f"  -> {meth_key}_with_verify {s_tag}: {res_v['ms_per_sample']:.2f} ms/ex | KV={res_v['mean_kv_kb']:.1f} KB | all_valid={res_v['all_valid_rate_n200']*100:.1f}%",
                    flush=True,
                )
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
    cot_ms = float(summary["m3_cot_10ep"]["ms_per_sample"]["mean"])
    rb_ms = float(summary["m3_route_b_10ep"]["ms_per_sample"]["mean"])
    rb_ver_ms = float(summary["m3_route_b_10ep_with_verify"]["ms_per_sample"]["mean"])

    report = {
        "dataset": "gsm8k_aug_test",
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
            "cascade_escalation_rate_eq100": esc_rate,
            "verify_overhead_ms": rb_ver_ms - rb_ms,
            "cascade_ms_no_verify": rb_ms + esc_rate * cot_ms,
            "cascade_speedup_no_verify": cot_ms / (rb_ms + esc_rate * cot_ms),
            "cascade_ms_with_verify": rb_ver_ms + esc_rate * cot_ms,
            "cascade_speedup_with_verify": cot_ms / (rb_ver_ms + esc_rate * cot_ms),
        },
        "per_seed": per_seed,
        "summary": summary,
    }
    _atomic_write_text(Path(args.out_json), json.dumps(report, indent=2))
    txt = format_report(report)
    _atomic_write_text(Path(args.out_txt), txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
