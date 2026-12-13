"""Track 1 (Wave 1): Verifier-Guided Best-of-N Search on locked Route B (12/4) checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.ood_math import load_ood_math_split
from dlm.eval.gsm8k_metrics import (
    compute_step_decodability,
    extract_steps,
    nums_equal,
    parse_number,
    safe_eval_expr,
    score_prediction,
    summarize_decodability,
)
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_colar_codec_gen import CodecCoLaRDataset, load_frozen_codec
from dlm.train.train_phase2_colar import collate_qsa, extract_colar_pred_answer


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def canonical_answer_key(ans_str: str) -> str:
    """Canonicalize extracted numeric or text answers so equivalent forms vote together."""
    s = str(ans_str).strip()
    val = parse_number(s)
    if val is not None:
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.8g}"
    return s.rstrip(".").lower()


def score_rollout_trace(
    pred_str: str,
    decoded_trace: str,
    gold_steps: Sequence[str],
    gold_answer: str,
    n_latents: int,
) -> Dict[str, object]:
    """Score one rollout's E2E answer and frozen-codec decoded arithmetic consistency."""
    ans_extracted = extract_colar_pred_answer(pred_str)
    ans_key = canonical_answer_key(ans_extracted)
    e2e_res = score_prediction(f"#### {ans_extracted}", gold_steps, gold_answer)

    pred_steps = extract_steps(decoded_trace)
    n_pred_steps = len(pred_steps)
    n_valid_steps = sum(
        1 for expr, _, val in pred_steps if nums_equal(safe_eval_expr(expr), val)
    )
    valid_step_frac = (n_valid_steps / n_pred_steps) if n_pred_steps > 0 else 0.0
    is_all_valid = (n_pred_steps > 0) and (n_valid_steps == n_pred_steps)

    dec_rec = compute_step_decodability(decoded_trace, gold_steps)
    return {
        "ans_extracted": ans_extracted,
        "ans_key": ans_key,
        "e2e_correct": bool(e2e_res.answer_correct),
        "n_latents": int(n_latents),
        "n_pred_steps": int(n_pred_steps),
        "n_valid_steps": int(n_valid_steps),
        "valid_step_frac": float(valid_step_frac),
        "is_all_valid": bool(is_all_valid),
        "dec_record": dec_rec,
    }


def _majority_vote_from_pool(
    pool_indexed: Sequence[Tuple[int, Dict[str, object]]],
    prefer_valid_tiebreak: bool = True,
) -> Tuple[str, Dict[str, object]]:
    """Select winning answer key by majority vote and pick its best representative rollout."""
    non_empty = [(idx, r) for idx, r in pool_indexed if r["ans_key"] != ""]
    active = non_empty if non_empty else list(pool_indexed)

    counts = Counter(r["ans_key"] for _, r in active)
    by_key: Dict[str, List[Tuple[int, Dict[str, object]]]] = {}
    for idx, r in active:
        by_key.setdefault(str(r["ans_key"]), []).append((idx, r))

    def _key_score(k: str) -> Tuple[float, ...]:
        items = by_key[k]
        earliest = min(idx for idx, _ in items)
        if prefer_valid_tiebreak:
            max_frac = max(float(r["valid_step_frac"]) for _, r in items)
            max_valid = max(int(r["n_valid_steps"]) for _, r in items)
            return (float(counts[k]), max_frac, float(max_valid), float(-earliest))
        return (float(counts[k]), float(-earliest))

    win_key = max(counts.keys(), key=_key_score)
    win_items = by_key[win_key]
    _, rep = max(
        win_items,
        key=lambda pair: (
            float(pair[1]["valid_step_frac"]),
            int(pair[1]["n_valid_steps"]),
            -pair[0],
        ),
    )
    return win_key, rep


def select_unweighted_majority(rollouts: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Unweighted majority vote over all N rollouts."""
    indexed = list(enumerate(rollouts))
    win_key, rep = _majority_vote_from_pool(indexed, prefer_valid_tiebreak=False)
    return {
        "chosen_ans_key": win_key,
        "answer_correct": bool(rep["e2e_correct"]),
        "rep_rollout": rep,
        "n_pool": len(rollouts),
    }


def select_verifier_filtered_majority(rollouts: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Filter to 100% ValidStep rollouts, falling back to highest valid-step fraction."""
    indexed = list(enumerate(rollouts))
    all_valid = [(idx, r) for idx, r in indexed if r["is_all_valid"]]
    if all_valid:
        pool = all_valid
        used_fallback = False
    else:
        best_frac = max(float(r["valid_step_frac"]) for r in rollouts)
        pool = [(idx, r) for idx, r in indexed if abs(float(r["valid_step_frac"]) - best_frac) <= 1e-9]
        used_fallback = True

    win_key, rep = _majority_vote_from_pool(pool, prefer_valid_tiebreak=True)

    # Also track single-best reranked trajectory for ablation visibility
    _, top1 = max(
        indexed,
        key=lambda pair: (
            1 if pair[1]["is_all_valid"] else 0,
            float(pair[1]["valid_step_frac"]),
            int(pair[1]["n_valid_steps"]),
            -pair[0],
        ),
    )
    return {
        "chosen_ans_key": win_key,
        "answer_correct": bool(rep["e2e_correct"]),
        "rep_rollout": rep,
        "rerank_top1_correct": bool(top1["e2e_correct"]),
        "n_pool": len(pool),
        "n_all_valid": len(all_valid),
        "used_fallback": used_fallback,
    }


def _summarize_selected(selected: Sequence[Dict[str, object]], has_gold_steps: bool) -> Dict[str, object]:
    n = max(1, len(selected))
    reps = [s["rep_rollout"] for s in selected]
    dec_records = [r["dec_record"] for r in reps]
    dec_sum = summarize_decodability(dec_records)

    tot_pred_steps = sum(int(r["n_pred_steps"]) for r in reps)
    tot_valid_steps = sum(int(r["n_valid_steps"]) for r in reps)
    valid_step_rate = (tot_valid_steps / tot_pred_steps) if tot_pred_steps > 0 else 0.0

    out: Dict[str, object] = {
        "n": len(selected),
        "answer_accuracy": sum(1 for s in selected if s["answer_correct"]) / n,
        "valid_step_rate": valid_step_rate,
        "all_valid_trace_rate": sum(1 for r in reps if r["is_all_valid"]) / n,
        "mean_n_latent_forward": sum(int(r["n_latents"]) for r in reps) / n,
        "step_full_decodability": dec_sum["full_step_decodability"] if has_gold_steps else None,
        "prob_all_steps": dec_sum["problem_full_step_decodability"] if has_gold_steps else None,
    }
    if "n_all_valid" in selected[0]:
        out["coverage_ge1_all_valid"] = sum(1 for s in selected if s["n_all_valid"] > 0) / n
        out["fallback_rate"] = sum(1 for s in selected if s["used_fallback"]) / n
        out["mean_pool_size"] = sum(int(s["n_pool"]) for s in selected) / n
        out["rerank_top1_accuracy"] = sum(1 for s in selected if s["rerank_top1_correct"]) / n
    return out


def aggregate_bon_metrics(
    greedy_rollouts: Sequence[Dict[str, object]],
    stochastic_rollouts_per_ex: Sequence[Sequence[Dict[str, object]]],
    n_values: Sequence[int] = (1, 4, 8),
    has_gold_steps: bool = True,
) -> Dict[str, object]:
    """Aggregate Greedy N=1, Unweighted Maj@N, Verifier-Filtered Maj@N, and Pass@N."""
    greedy_sel = [{"answer_correct": bool(r["e2e_correct"]), "rep_rollout": r} for r in greedy_rollouts]
    report: Dict[str, object] = {
        "greedy_n1": _summarize_selected(greedy_sel, has_gold_steps=has_gold_steps),
        "by_n": {},
    }
    n_ex = max(1, len(stochastic_rollouts_per_ex))
    for n_val in n_values:
        maj_sel = [select_unweighted_majority(rs[:n_val]) for rs in stochastic_rollouts_per_ex]
        ver_sel = [select_verifier_filtered_majority(rs[:n_val]) for rs in stochastic_rollouts_per_ex]
        pass_at_n = sum(1 for rs in stochastic_rollouts_per_ex if any(r["e2e_correct"] for r in rs[:n_val])) / n_ex
        report["by_n"][str(n_val)] = {
            "unweighted_maj": _summarize_selected(maj_sel, has_gold_steps=has_gold_steps),
            "verifier_filtered_maj": _summarize_selected(ver_sel, has_gold_steps=has_gold_steps),
            "pass_at_n": pass_at_n,
        }
    return report


@torch.no_grad()
def run_rollout_pass(
    model: CodecTargetCoLaR,
    examples: Sequence[object],
    batch_size: int = 32,
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
    latent_temperature: float = 0.0,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], float]:
    """Run one full pass over `examples` and decode intermediate latents via frozen codec."""
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    model.eval()
    ds = CodecCoLaRDataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)
    device = next(model.llm.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    rollouts: List[Dict[str, object]] = []
    for batch in loader:
        pred_ids, n_lat, z_seq, _ = model.latent_generate(
            questions=batch["question"],
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=latent_temperature,
            do_sample_answer=False,
            greedy_eol=True,
            return_latent_info=True,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]

        flat_z, counts = [], []
        if z_seq.shape[1] > 0:
            for b, n_b in enumerate(n_lat_list):
                n_use = min(n_b, z_seq.shape[1])
                if n_use > 0:
                    flat_z.append(model.codec.unstandardize(z_seq[b, :n_use]))
                counts.append(n_use)
        else:
            counts = [0] * len(pred_strs)

        dec_strs = [""] * len(pred_strs)
        if flat_z:
            pred_chunks, _ = model.codec.decode_chunk_ids_and_text(
                torch.cat(flat_z, dim=0), model.codec_tokenizer
            )
            off = 0
            for b, cnt in enumerate(counts):
                if cnt > 0:
                    ids_b = [tid for ch in pred_chunks[off : off + cnt] for tid in ch]
                    dec_strs[b] = model.codec_tokenizer.decode(ids_b, skip_special_tokens=True)
                    off += cnt

        for b, ex in enumerate(batch["example"]):
            rollouts.append(
                score_rollout_trace(
                    pred_str=pred_strs[b],
                    decoded_trace=dec_strs[b],
                    gold_steps=ex.steps,
                    gold_answer=ex.answer,
                    n_latents=n_lat_list[b],
                )
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return rollouts, elapsed


@torch.no_grad()
def benchmark_bon_bs1_latency(
    model: CodecTargetCoLaR,
    examples: Sequence[object],
    n_values: Sequence[int] = (1, 4, 8),
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
    eval_seed: int = 1000,
) -> Dict[str, object]:
    """Measure bs=1 latency (including codec verification) for greedy N=1 and parallel-batched B=N."""
    model.eval()
    device = next(model.llm.parameters()).device

    def _run_one(question: str, n_cand: int, temp: float, include_decode: bool) -> None:
        _, n_lat, z_seq, _ = model.latent_generate(
            questions=[question] * n_cand,
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=temp,
            do_sample_answer=False,
            greedy_eol=True,
            return_latent_info=True,
        )
        if include_decode and z_seq.shape[1] > 0:
            n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]
            flat_z = [
                model.codec.unstandardize(z_seq[b, : min(n_b, z_seq.shape[1])])
                for b, n_b in enumerate(n_lat_list)
                if min(n_b, z_seq.shape[1]) > 0
            ]
            if flat_z:
                model.codec.decode_chunk_ids_and_text(torch.cat(flat_z, dim=0), model.codec_tokenizer)

    for ex in examples[:2]:
        _run_one(ex.question, 1, 0.0, False)

    out: Dict[str, object] = {"n_samples": len(examples)}
    configs = [("greedy_n1", 1, 0.0, False)] + [
        (f"bon_n{n_v}_parallel", int(n_v), 1.0, True) for n_v in n_values
    ]
    for tag, n_cand, temp, inc_dec in configs:
        torch.manual_seed(eval_seed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for ex in examples:
            _run_one(ex.question, n_cand, temp, inc_dec)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        el = time.perf_counter() - t0
        out[tag] = {
            "n_candidates": n_cand,
            "wall_clock_sec": el,
            "ms_per_sample": (el / max(1, len(examples))) * 1000.0,
        }
    return out


def format_bon_report(report: Dict[str, object]) -> str:
    lines = [
        "====================================================================================================================",
        f" Track 1: Verifier-Guided Best-of-N Search on {report['run_dir']} (temp={report['latent_temperature']}, seed={report['eval_seed']})",
        "====================================================================================================================",
        f"{'Dataset':<12s} | {'Method':<22s} | {'E2E':>7s} | {'ValidStep':>9s} | {'StepFullD':>9s} | {'ProbAll':>8s} | {'#L':>5s} | {'Pass@N':>7s} | {'Batch ms/ex':>11s}",
        "-" * 116,
    ]
    for ds_name, ds_blk in report["datasets"].items():
        g = ds_blk["metrics"]["greedy_n1"]
        b_lat = ds_blk["batch_ms_per_ex"]
        def _pct(v): return f"{v*100:6.2f}%" if v is not None else "   N/A "
        lines.append(
            f"{ds_name:<12s} | {'Greedy N=1':<22s} | {_pct(g['answer_accuracy'])} | {_pct(g['valid_step_rate']):>9s} | "
            f"{_pct(g['step_full_decodability']):>9s} | {_pct(g['prob_all_steps']):>8s} | {g['mean_n_latent_forward']:5.2f} | {'   N/A ':>7s} | {b_lat['greedy_n1']:11.2f}"
        )
        for n_str, nb in ds_blk["metrics"]["by_n"].items():
            um = nb["unweighted_maj"]
            vm = nb["verifier_filtered_maj"]
            p_n = nb["pass_at_n"]
            n_int = int(n_str)
            lines.append(
                f"{ds_name:<12s} | {f'Unweighted Maj@{n_int}':<22s} | {_pct(um['answer_accuracy'])} | {_pct(um['valid_step_rate']):>9s} | "
                f"{_pct(um['step_full_decodability']):>9s} | {_pct(um['prob_all_steps']):>8s} | {um['mean_n_latent_forward']:5.2f} | {_pct(p_n)} | {b_lat[n_str]:11.2f}"
            )
            lines.append(
                f"{ds_name:<12s} | {f'Verifier Maj@{n_int}':<22s} | {_pct(vm['answer_accuracy'])} | {_pct(vm['valid_step_rate']):>9s} | "
                f"{_pct(vm['step_full_decodability']):>9s} | {_pct(vm['prob_all_steps']):>8s} | {vm['mean_n_latent_forward']:5.2f} | {_pct(p_n)} | {b_lat[n_str]:11.2f}"
            )
        lines.append("-" * 116)

    eff = report.get("efficiency_bs1", {})
    if eff:
        lines.append("")
        lines.append(f"--- Pareto Table: bs=1 Latency (n={eff.get('n_samples', 0)} GSM8K Test) vs. GSM8K Accuracy ---")
        gsm_m = report["datasets"]["gsm8k"]["metrics"]
        gsm_b = report["datasets"]["gsm8k"]["batch_ms_per_ex"]
        lines.append(
            f"  Greedy N=1         : bs1={eff['greedy_n1']['ms_per_sample']:6.1f} ms/ex | batch={gsm_b['greedy_n1']:5.2f} ms/ex | E2E={gsm_m['greedy_n1']['answer_accuracy']*100:.2f}%"
        )
        for n_str, nb in gsm_m["by_n"].items():
            tag = f"bon_n{n_str}_parallel"
            seq_ms = eff["greedy_n1"]["ms_per_sample"] * int(n_str)
            par_ms = eff[tag]["ms_per_sample"] if tag in eff else seq_ms
            lines.append(
                f"  Verifier Maj@{n_str:<2s}    : bs1(par/seq)={par_ms:6.1f}/{seq_ms:6.1f} ms/ex | batch={gsm_b[n_str]:5.2f} ms/ex | "
                f"UnwMaj={nb['unweighted_maj']['answer_accuracy']*100:.2f}% | VerMaj={nb['verifier_filtered_maj']['answer_accuracy']*100:.2f}% | "
                f"Pass@{n_str}={nb['pass_at_n']*100:.2f}% | >=1Valid={nb['verifier_filtered_maj']['coverage_ge1_all_valid']*100:.1f}%"
            )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Evaluate Verifier-Guided Best-of-N Search on Route B")
    p.add_argument("--run-dir", default="outputs/m3_route_b_10ep_s0")
    p.add_argument("--model-name", default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct")
    p.add_argument("--n-values", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--latent-temperature", type=float, default=1.0)
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--bs1-samples", type=int, default=100)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--skip-bs1", action="store_true")
    p.add_argument("--out-json", default="outputs/route_b_verifier_bon_s0.json")
    p.add_argument("--out-txt", default="outputs/route_b_verifier_bon_s0.txt")
    args = p.parse_args()

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    run_dir = Path(args.run_dir)
    ck = torch.load(run_dir / "colar_codec_gen_final.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]

    codec = load_frozen_codec(cfg["codec_ckpt"], device, dtype, model_name_override=args.model_name)
    ctok = AutoTokenizer.from_pretrained(args.model_name)
    if ctok.pad_token is None:
        ctok.pad_token = ctok.eos_token
    tok = AutoTokenizer.from_pretrained(args.model_name)
    tok.add_special_tokens({"pad_token": "[PAD]"})

    base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype)
    base.resize_token_embeddings(len(tok))
    base.config.use_cache = False
    base.generation_config.pad_token_id = tok.pad_token_id
    base.generation_config.eos_token_id = tok.eos_token_id

    mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")).split(",") if m.strip()]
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
        max_q_len=int(cfg.get("max_q_len", 512)),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()

    max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))
    n_max = max(args.n_values)
    n_sorted = sorted(set(args.n_values))

    splits = load_gsm8k_aug_splits(mode="cot", seed=0)
    datasets_to_eval: List[Tuple[str, List[object], bool]] = [
        ("gsm8k", list(splits["test"]), True),
        ("svamp", load_ood_math_split("svamp"), False),
        ("gsm_hard", load_ood_math_split("gsm_hard"), False),
        ("multiarith", load_ood_math_split("multiarith"), False),
    ]

    datasets_report: Dict[str, object] = {}
    for ds_name, exs, has_gold in datasets_to_eval:
        if args.max_examples is not None:
            exs = exs[: args.max_examples]
        print(f"[bon] Evaluating {ds_name} (n={len(exs)}, N={n_sorted})...", flush=True)
        greedy_rollouts, greedy_sec = run_rollout_pass(
            model,
            exs,
            batch_size=args.batch_size,
            max_n_latent_forward=max_lat_fwd,
            latent_temperature=0.0,
        )
        per_ex_stoch: List[List[Dict[str, object]]] = [[] for _ in range(len(exs))]
        cum_stoch_secs: List[float] = []
        tot_s = 0.0
        for k in range(n_max):
            r_k, sec_k = run_rollout_pass(
                model,
                exs,
                batch_size=args.batch_size,
                max_n_latent_forward=max_lat_fwd,
                latent_temperature=args.latent_temperature,
                seed=args.eval_seed + k,
            )
            tot_s += sec_k
            cum_stoch_secs.append(tot_s)
            for idx_e, r in enumerate(r_k):
                per_ex_stoch[idx_e].append(r)

        metrics_ds = aggregate_bon_metrics(
            greedy_rollouts,
            per_ex_stoch,
            n_values=n_sorted,
            has_gold_steps=has_gold,
        )
        batch_ms = {
            "greedy_n1": (greedy_sec / max(1, len(exs))) * 1000.0,
            **{str(nv): (cum_stoch_secs[nv - 1] / max(1, len(exs))) * 1000.0 for nv in n_sorted},
        }
        datasets_report[ds_name] = {
            "n_examples": len(exs),
            "metrics": metrics_ds,
            "batch_ms_per_ex": batch_ms,
        }

    eff_bs1 = {}
    if not args.skip_bs1:
        gsm_test = list(splits["test"])[: args.bs1_samples]
        print(f"[bon] Benchmarking bs=1 Pareto latency (n={len(gsm_test)})...", flush=True)
        eff_bs1 = benchmark_bon_bs1_latency(
            model,
            gsm_test,
            n_values=n_sorted,
            max_n_latent_forward=max_lat_fwd,
            eval_seed=args.eval_seed,
        )

    full_report = {
        "run_dir": str(run_dir),
        "model_name": args.model_name,
        "n_values": n_sorted,
        "latent_temperature": args.latent_temperature,
        "eval_seed": args.eval_seed,
        "datasets": datasets_report,
        "efficiency_bs1": eff_bs1,
    }
    _atomic_write_text(Path(args.out_json), json.dumps(full_report, indent=2))
    txt = format_bon_report(full_report)
    _atomic_write_text(Path(args.out_txt), txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
