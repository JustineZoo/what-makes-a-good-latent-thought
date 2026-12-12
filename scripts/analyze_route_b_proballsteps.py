"""CPU-friendly conditional E2E accuracy (ProbAllSteps) and per-step accuracy (j=1..8) analysis for Route B."""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.eval.gsm8k_metrics import (
    _norm_expr,
    compute_step_decodability,
    extract_steps,
    nums_equal,
    score_prediction,
)
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_colar_codec_gen import (
    CodecCoLaRDataset,
    _decode_until_eos,
    load_frozen_codec,
)
from dlm.train.train_phase2_colar import collate_qsa, extract_colar_pred_answer

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _step_match_flags(
    pred_trace: str,
    gold_steps: Sequence[str],
) -> Tuple[List[bool], List[bool], List[bool]]:
    """Return per-gold-step `(val_ok, full_ok, present)` lists aligned with `extract_steps(gold_steps)`."""
    gold_parsed = extract_steps(gold_steps)
    pred_parsed = extract_steps(pred_trace)
    n_pred = len(pred_parsed)
    val_ok: List[bool] = []
    full_ok: List[bool] = []
    present: List[bool] = []
    for i, (g_expr, _, g_val) in enumerate(gold_parsed):
        if i >= n_pred:
            present.append(False)
            val_ok.append(False)
            full_ok.append(False)
            continue
        present.append(True)
        p_expr, _, p_val = pred_parsed[i]
        v_match = nums_equal(p_val, g_val)
        f_match = bool(v_match and (_norm_expr(p_expr) == _norm_expr(g_expr)))
        val_ok.append(bool(v_match))
        full_ok.append(f_match)
    return val_ok, full_ok, present


def score_example_record(
    idx: int,
    pred_answer_str: str,
    decoded_trace_str: str,
    gold_steps: Sequence[str],
    gold_answer: str,
    tf_trace_str: Optional[str] = None,
    n_latent_forward: Optional[int] = None,
) -> Dict[str, object]:
    """Score one example for E2E answer correctness, ProbAllSteps, and per-step accuracy."""
    ans_extracted = extract_colar_pred_answer(pred_answer_str)
    e2e_res = score_prediction(f"#### {ans_extracted}", gold_steps, gold_answer)
    fr_res = score_prediction(decoded_trace_str, gold_steps, gold_answer)
    dec = compute_step_decodability(decoded_trace_str, gold_steps)

    fr_val_ok, fr_full_ok, fr_present = _step_match_flags(decoded_trace_str, gold_steps)
    rec: Dict[str, object] = {
        "idx": idx,
        "gold_answer": str(gold_answer),
        "pred_answer_raw": pred_answer_str,
        "pred_answer_extracted": ans_extracted,
        "e2e_answer_correct": bool(e2e_res.answer_correct),
        "fr_trace_answer_correct": bool(fr_res.answer_correct),
        "fr_step_exact_acc": float(fr_res.step_exact_acc),
        "fr_error_type": fr_res.error_type,
        "fr_first_error_pos": int(fr_res.first_error_pos),
        "n_gold_steps": int(dec["n_gold_steps"]),
        "n_pred_steps": int(dec["n_pred_steps"]),
        "value_matches": int(dec["value_matches"]),
        "full_step_matches": int(dec["full_step_matches"]),
        "valid_pred_steps": int(dec["valid_pred_steps"]),
        "prob_all_steps": bool(dec["all_steps_full_match"]),
        "prob_val": bool(dec["all_steps_value_match"]),
        "fr_step_val_ok": fr_val_ok,
        "fr_step_full_ok": fr_full_ok,
        "fr_step_present": fr_present,
        "n_latent_forward": int(n_latent_forward) if n_latent_forward is not None else None,
    }
    if tf_trace_str is not None:
        tf_res = score_prediction(tf_trace_str, gold_steps, gold_answer)
        tf_val_ok, tf_full_ok, tf_present = _step_match_flags(tf_trace_str, gold_steps)
        rec["tf_step_exact_acc"] = float(tf_res.step_exact_acc)
        rec["tf_step_val_ok"] = tf_val_ok
        rec["tf_step_full_ok"] = tf_full_ok
        rec["tf_step_present"] = tf_present
    return rec


def _cond_bucket(subset: Sequence[Dict[str, object]], total_n: int) -> Dict[str, object]:
    cnt = len(subset)
    e2e_ok = sum(1 for r in subset if r["e2e_answer_correct"])
    fr_ans_ok = sum(1 for r in subset if r["fr_trace_answer_correct"])
    return {
        "count": cnt,
        "fraction": cnt / max(1, total_n),
        "e2e_correct_count": e2e_ok,
        "e2e_answer_accuracy": (e2e_ok / cnt) if cnt > 0 else None,
        "fr_trace_answer_accuracy": (fr_ans_ok / cnt) if cnt > 0 else None,
    }


def aggregate_records(records: Sequence[Dict[str, object]], max_step_idx: int = 8) -> Dict[str, object]:
    """Compute overall, ProbAllSteps-conditioned, and per-step-index (j=1..8) metrics."""
    n = len(records)
    if n == 0:
        return {}

    tot_gold = sum(int(r["n_gold_steps"]) for r in records)
    tot_pred = sum(int(r["n_pred_steps"]) for r in records)
    tot_val = sum(int(r["value_matches"]) for r in records)
    tot_full = sum(int(r["full_step_matches"]) for r in records)
    tot_valid = sum(int(r["valid_pred_steps"]) for r in records)

    overall = {
        "n": n,
        "e2e_answer_accuracy": sum(1 for r in records if r["e2e_answer_correct"]) / n,
        "fr_step_exact_accuracy": sum(float(r["fr_step_exact_acc"]) for r in records) / n,
        "prob_all_steps": sum(1 for r in records if r["prob_all_steps"]) / n,
        "prob_val": sum(1 for r in records if r["prob_val"]) / n,
        "step_value_decodability": tot_val / max(1, tot_gold),
        "step_full_decodability": tot_full / max(1, tot_gold),
        "valid_step_rate": tot_valid / max(1, tot_pred),
        "n_gold_steps": tot_gold,
        "n_pred_steps": tot_pred,
    }
    has_tf = all("tf_step_exact_acc" in r for r in records)
    if has_tf:
        overall["tf_step_exact_accuracy"] = sum(float(r["tf_step_exact_acc"]) for r in records) / n

    prob_true = [r for r in records if r["prob_all_steps"]]
    prob_false = [r for r in records if not r["prob_all_steps"]]
    val_true = [r for r in records if r["prob_val"]]
    val_false = [r for r in records if not r["prob_val"]]

    by_step_index: List[Dict[str, object]] = []
    for j in range(1, max_step_idx + 1):
        idx = j - 1
        with_j = [r for r in records if len(r["fr_step_val_ok"]) >= j]
        n_j = len(with_j)
        val_hits = sum(1 for r in with_j if r["fr_step_val_ok"][idx])
        full_hits = sum(1 for r in with_j if r["fr_step_full_ok"][idx])
        pres_hits = sum(1 for r in with_j if r["fr_step_present"][idx])
        row: Dict[str, object] = {
            "step_index": j,
            "n_examples_with_step": n_j,
            "fr_step_exact_hits": val_hits,
            "fr_step_exact_accuracy": (val_hits / n_j) if n_j > 0 else None,
            "fr_step_full_hits": full_hits,
            "fr_step_full_accuracy": (full_hits / n_j) if n_j > 0 else None,
            "fr_step_present_rate": (pres_hits / n_j) if n_j > 0 else None,
        }
        if has_tf:
            tf_val_hits = sum(1 for r in with_j if r["tf_step_val_ok"][idx])
            tf_full_hits = sum(1 for r in with_j if r["tf_step_full_ok"][idx])
            row["tf_step_exact_accuracy"] = (tf_val_hits / n_j) if n_j > 0 else None
            row["tf_step_full_accuracy"] = (tf_full_hits / n_j) if n_j > 0 else None
        by_step_index.append(row)

    return {
        "overall": overall,
        "conditioned_on_prob_all_steps": {
            "true": _cond_bucket(prob_true, n),
            "false": _cond_bucket(prob_false, n),
        },
        "conditioned_on_prob_val": {
            "true": _cond_bucket(val_true, n),
            "false": _cond_bucket(val_false, n),
        },
        "by_step_index": by_step_index,
    }


def summarize_across_seeds(seed_summaries: Sequence[Dict[str, object]], max_step_idx: int = 8) -> Dict[str, object]:
    """Compute cross-seed mean/std (sample std, ddof=1) for conditional E2E and step-index curves."""
    def _mean_std(vals: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
        clean = [float(v) for v in vals if v is not None]
        if not clean:
            return {"mean": None, "std": None, "values": []}
        return {
            "mean": statistics.mean(clean),
            "std": statistics.stdev(clean) if len(clean) > 1 else 0.0,
            "values": clean,
        }

    cond_true_acc = _mean_std(
        [s["conditioned_on_prob_all_steps"]["true"]["e2e_answer_accuracy"] for s in seed_summaries]
    )
    cond_false_acc = _mean_std(
        [s["conditioned_on_prob_all_steps"]["false"]["e2e_answer_accuracy"] for s in seed_summaries]
    )
    cond_true_cnt = _mean_std([s["conditioned_on_prob_all_steps"]["true"]["count"] for s in seed_summaries])
    cond_false_cnt = _mean_std([s["conditioned_on_prob_all_steps"]["false"]["count"] for s in seed_summaries])

    val_true_acc = _mean_std([s["conditioned_on_prob_val"]["true"]["e2e_answer_accuracy"] for s in seed_summaries])
    val_false_acc = _mean_std([s["conditioned_on_prob_val"]["false"]["e2e_answer_accuracy"] for s in seed_summaries])

    step_rows = []
    for j in range(1, max_step_idx + 1):
        idx = j - 1
        rows_j = [s["by_step_index"][idx] for s in seed_summaries]
        row = {
            "step_index": j,
            "n_examples_with_step": rows_j[0]["n_examples_with_step"],
            "fr_step_exact_accuracy": _mean_std([r["fr_step_exact_accuracy"] for r in rows_j]),
            "fr_step_full_accuracy": _mean_std([r["fr_step_full_accuracy"] for r in rows_j]),
            "fr_step_present_rate": _mean_std([r["fr_step_present_rate"] for r in rows_j]),
        }
        if "tf_step_exact_accuracy" in rows_j[0]:
            row["tf_step_exact_accuracy"] = _mean_std([r["tf_step_exact_accuracy"] for r in rows_j])
            row["tf_step_full_accuracy"] = _mean_std([r["tf_step_full_accuracy"] for r in rows_j])
        step_rows.append(row)

    return {
        "n_seeds": len(seed_summaries),
        "overall": {
            "e2e_answer_accuracy": _mean_std([s["overall"]["e2e_answer_accuracy"] for s in seed_summaries]),
            "fr_step_exact_accuracy": _mean_std([s["overall"]["fr_step_exact_accuracy"] for s in seed_summaries]),
            "prob_all_steps": _mean_std([s["overall"]["prob_all_steps"] for s in seed_summaries]),
            "prob_val": _mean_std([s["overall"]["prob_val"] for s in seed_summaries]),
            "step_full_decodability": _mean_std([s["overall"]["step_full_decodability"] for s in seed_summaries]),
        },
        "conditioned_on_prob_all_steps": {
            "true_e2e_answer_accuracy": cond_true_acc,
            "false_e2e_answer_accuracy": cond_false_acc,
            "true_count": cond_true_cnt,
            "false_count": cond_false_cnt,
        },
        "conditioned_on_prob_val": {
            "true_e2e_answer_accuracy": val_true_acc,
            "false_e2e_answer_accuracy": val_false_acc,
        },
        "by_step_index": step_rows,
    }


@torch.no_grad()
def evaluate_run_per_example(
    run_dir: Path,
    test_examples: Sequence[object],
    model_name: str,
    batch_size: int = 32,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
    eval_teacher_forced: bool = True,
    merge_lora: bool = False,
) -> Tuple[List[Dict[str, object]], float]:
    """Run evaluation on `run_dir` and collect per-example E2E + decoded trace records."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt_p = run_dir / "colar_codec_gen_final.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    if device is None:
        device = torch.device("cpu")

    codec = load_frozen_codec(cfg["codec_ckpt"], device, dtype, model_name_override=model_name)
    ctok = AutoTokenizer.from_pretrained(model_name)
    if ctok.pad_token is None:
        ctok.pad_token = ctok.eos_token
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.add_special_tokens({"pad_token": "[PAD]"})

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    base.resize_token_embeddings(len(tok))
    base.config.use_cache = False
    base.generation_config.pad_token_id = tok.pad_token_id
    base.generation_config.eos_token_id = tok.eos_token_id

    mods_str = str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"))
    mods = [m.strip() for m in mods_str.split(",") if m.strip()]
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

    if merge_lora:
        model.llm = model.llm.merge_and_unload()
        model.codec.encoder = model.codec.encoder.merge_and_unload()
        model.codec.decoder = model.codec.decoder.merge_and_unload()

    max_lat_fwd = int(cfg.get("max_n_latent_forward", 160 if codec.cfg.R == 1 else 64))
    ds = CodecCoLaRDataset(test_examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)
    use_var_decode = bool(
        getattr(model.codec.cfg, "chunk_local_decode", False)
        or getattr(model.codec.cfg, "residual_colar", False)
        or getattr(model.codec.cfg, "chunk_strategy", "fixed") == "compute_aware"
    )

    records: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    idx_offset = 0
    total_batches = len(loader)
    for b_idx, batch in enumerate(loader, start=1):
        pred_ids, n_lat, z_seq, _ = model.latent_generate(
            questions=batch["question"],
            max_n_latent_forward=max_lat_fwd,
            max_new_tokens=24,
            latent_temperature=0.0,
            do_sample_answer=False,
            greedy_eol=True,
            return_latent_info=True,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]

        dec_strs = [""] * len(pred_strs)
        tf_dec_strs: Optional[List[str]] = [""] * len(pred_strs) if eval_teacher_forced else None
        q_codec_texts = [ex.prompt for ex in batch["example"]]
        step_lists = [ex.steps for ex in batch["example"]]

        if use_var_decode:
            if z_seq.shape[1] > 0:
                flat_z, counts = [], []
                for b, n_b in enumerate(n_lat_list):
                    n_use = min(n_b, z_seq.shape[1])
                    if n_use > 0:
                        flat_z.append(model.codec.unstandardize(z_seq[b, :n_use]))
                    counts.append(n_use)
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
            if eval_teacher_forced:
                assert tf_dec_strs is not None
                _, tf_z, tf_mask = model.teacher_forced_latents(
                    batch["question"], batch["steps"], batch["answer"], prompts=q_codec_texts, step_lists=step_lists
                )
                flat_tf, tf_counts = [], []
                for b in range(len(pred_strs)):
                    n_gold = int(tf_mask[b].sum().item())
                    if n_gold > 0:
                        flat_tf.append(model.codec.unstandardize(tf_z[b, :n_gold]))
                    tf_counts.append(n_gold)
                if flat_tf:
                    tf_chunks, _ = model.codec.decode_chunk_ids_and_text(
                        torch.cat(flat_tf, dim=0), model.codec_tokenizer
                    )
                    off = 0
                    for b, cnt in enumerate(tf_counts):
                        if cnt > 0:
                            ids_b = [tid for ch in tf_chunks[off : off + cnt] for tid in ch]
                            tf_dec_strs[b] = model.codec_tokenizer.decode(ids_b, skip_special_tokens=True)
                            off += cnt
        else:
            orig_side = getattr(model.codec_tokenizer, "padding_side", "right")
            model.codec_tokenizer.padding_side = "left"
            try:
                qc_enc = model.codec_tokenizer(q_codec_texts, return_tensors="pt", add_special_tokens=True, padding=True)
            finally:
                model.codec_tokenizer.padding_side = orig_side
            qc_ids = qc_enc["input_ids"].to(device)
            qc_mask = qc_enc["attention_mask"].to(device)
            if z_seq.shape[1] > 0:
                for b, n_b in enumerate(n_lat_list):
                    if n_b <= 0:
                        continue
                    z_b = model.codec.unstandardize(z_seq[b : b + 1, :n_b])
                    out_len_b = min(model.max_cot_len, n_b * model.R)
                    dec_logits = model.codec.decode_logits(z_b, qc_ids[b : b + 1], qc_mask[b : b + 1], out_len=out_len_b)
                    dec_ids = dec_logits.argmax(dim=-1).cpu()[0].tolist()
                    dec_strs[b] = _decode_until_eos(dec_ids, model.codec_tokenizer)
            if eval_teacher_forced:
                assert tf_dec_strs is not None
                _, tf_z, tf_mask = model.teacher_forced_latents(
                    batch["question"], batch["steps"], batch["answer"], prompts=q_codec_texts, step_lists=step_lists
                )
                for b in range(len(pred_strs)):
                    n_gold = int(tf_mask[b].sum().item())
                    if n_gold <= 0:
                        continue
                    z_tf_b = model.codec.unstandardize(tf_z[b : b + 1, :n_gold])
                    out_len_b = min(model.max_cot_len, n_gold * model.R)
                    tf_logits = model.codec.decode_logits(z_tf_b, qc_ids[b : b + 1], qc_mask[b : b + 1], out_len=out_len_b)
                    tf_ids = tf_logits.argmax(dim=-1).cpu()[0].tolist()
                    tf_dec_strs[b] = _decode_until_eos(tf_ids, model.codec_tokenizer)

        for b, (ex, p_str, d_str) in enumerate(zip(batch["example"], pred_strs, dec_strs)):
            tf_s = tf_dec_strs[b] if tf_dec_strs is not None else None
            records.append(
                score_example_record(
                    idx=idx_offset + b,
                    pred_answer_str=p_str,
                    decoded_trace_str=d_str,
                    gold_steps=ex.steps,
                    gold_answer=ex.answer,
                    tf_trace_str=tf_s,
                    n_latent_forward=n_lat_list[b],
                )
            )
        idx_offset += len(pred_strs)
        if b_idx == 1 or b_idx % 10 == 0 or b_idx == total_batches:
            print(f"  [{run_dir.name}] batch {b_idx}/{total_batches} ({idx_offset}/{len(test_examples)}) | {time.perf_counter()-t0:.1f}s", flush=True)

    elapsed = time.perf_counter() - t0
    del model, llm, base, codec
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records, elapsed


def plot_step_exact_by_index(report: Dict[str, object], out_plot: Path) -> None:
    """Plot step-exact accuracy by step index j=1..8 (mean ± std across seeds, plus conditioned bars)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cross = report["cross_seed"]
    rows = cross["by_step_index"]
    js = [r["step_index"] for r in rows]
    ns = [r["n_examples_with_step"] for r in rows]

    fr_val_m = [r["fr_step_exact_accuracy"]["mean"] * 100.0 for r in rows]
    fr_val_s = [(r["fr_step_exact_accuracy"]["std"] or 0.0) * 100.0 for r in rows]
    fr_full_m = [r["fr_step_full_accuracy"]["mean"] * 100.0 for r in rows]
    fr_full_s = [(r["fr_step_full_accuracy"]["std"] or 0.0) * 100.0 for r in rows]
    has_tf = "tf_step_exact_accuracy" in rows[0]

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel A: Step-exact accuracy by step index j = 1..8
    if has_tf:
        tf_val_m = [r["tf_step_exact_accuracy"]["mean"] * 100.0 for r in rows]
        tf_val_s = [(r["tf_step_exact_accuracy"]["std"] or 0.0) * 100.0 for r in rows]
        ax1.errorbar(
            js, tf_val_m, yerr=tf_val_s, marker="s", linewidth=2.0, capsize=3.5,
            color="#4C72B0", linestyle="--", label="Teacher-Forced Step-Exact (Value)",
        )
    ax1.errorbar(
        js, fr_val_m, yerr=fr_val_s, marker="o", linewidth=2.4, capsize=4.0,
        color="#2B8A3E", label="Free-Running Step-Exact (Value)",
    )
    ax1.errorbar(
        js, fr_full_m, yerr=fr_full_s, marker="^", linewidth=2.0, capsize=3.5,
        color="#D9480F", linestyle="-.", label="Free-Running Full Step (Expr + Value)",
    )

    # Annotate exact percentages and sample counts N_j
    for j, ym, nj in zip(js, fr_val_m, ns):
        ax1.annotate(
            f"{ym:.1f}%\n(n={nj})",
            xy=(j, ym),
            xytext=(0, -24 if ym > 75 else 10),
            textcoords="offset points",
            ha="center",
            va="top" if ym > 75 else "bottom",
            fontsize=8.0,
            color="#1B5E20",
        )

    ax1.set_xticks(js)
    ax1.set_xticklabels([f"j={j}" for j in js])
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("Reasoning Step Index (j = 1 … 8)")
    ax1.set_ylabel("Step-Exact Accuracy (%)")
    ax1.set_title("10-Epoch Route B: Step-Exact Accuracy by Step Index (3 seeds)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", frameon=True, fontsize=8.8)

    # Panel B: E2E Answer Accuracy conditioned on ProbAllSteps == True vs False
    cond = cross["conditioned_on_prob_all_steps"]
    ov = cross["overall"]["e2e_answer_accuracy"]
    labels = ["ProbAllSteps\n== True", "ProbAllSteps\n== False", "All Test\nExamples"]
    means = [
        cond["true_e2e_answer_accuracy"]["mean"] * 100.0,
        cond["false_e2e_answer_accuracy"]["mean"] * 100.0,
        ov["mean"] * 100.0,
    ]
    stds = [
        (cond["true_e2e_answer_accuracy"]["std"] or 0.0) * 100.0,
        (cond["false_e2e_answer_accuracy"]["std"] or 0.0) * 100.0,
        (ov["std"] or 0.0) * 100.0,
    ]
    cnt_t = cond["true_count"]["mean"]
    cnt_f = cond["false_count"]["mean"]
    sub_labels = [f"n≈{cnt_t:.0f}/seed", f"n≈{cnt_f:.0f}/seed", "n=1319/seed"]
    colors = ["#2B8A3E", "#C92A2A", "#495057"]

    bars = ax2.bar(labels, means, yerr=stds, capsize=5, color=colors, width=0.56, alpha=0.9)
    for bar, m, s, sub in zip(bars, means, stds, sub_labels):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + s + 1.5,
            f"{m:.2f}±{s:.2f}%\n({sub})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("GSM8K E2E Answer Accuracy (%)")
    ax2.set_title("E2E Answer Accuracy | ProbAllSteps")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Analyze 10-epoch Route B ProbAllSteps conditional E2E & per-step accuracy")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument(
        "--run-dirs",
        nargs="+",
        default=[
            "outputs/m3_route_b_10ep_s0",
            "outputs/m3_route_b_10ep_s1",
            "outputs/m3_route_b_10ep_s2",
        ],
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--skip-tf", action="store_true")
    p.add_argument("--merge-lora", action="store_true")
    p.add_argument("--from-json", default=None, help="Re-aggregate and re-plot from an existing output JSON without model inference")
    p.add_argument("--merge-jsons", nargs="+", default=None, help="Merge per-seed JSONs into combined report + plot")
    p.add_argument("--out-json", default="outputs/m3_route_b_10ep_proballsteps_analysis.json")
    p.add_argument("--out-plot", default="outputs/m3_route_b_10ep_step_exact_by_index.png")
    return p.parse_args()


def merge_seed_jsons(json_paths: Sequence[Path], out_json: Path, out_plot: Path) -> Dict[str, object]:
    """Merge independent per-seed analysis JSONs into a combined multi-seed report and plot."""
    per_seed: Dict[str, object] = {}
    seed_summaries: List[Dict[str, object]] = []
    pooled_records: List[Dict[str, object]] = []
    run_dirs: List[str] = []
    model_name = DEFAULT_MODEL
    dtype_str = "fp32"
    merge_lora = False

    for jp in json_paths:
        data = json.loads(jp.read_text())
        model_name = data.get("model_name", model_name)
        dtype_str = data.get("dtype", dtype_str)
        merge_lora = bool(data.get("merge_lora", merge_lora))
        run_dirs.extend(data.get("run_dirs", []))
        for seed_key, entry in data["per_seed"].items():
            per_seed[seed_key] = entry
            seed_summaries.append(entry["summary"])
            pooled_records.extend(entry["records"])

    report = {
        "model_name": model_name,
        "dtype": dtype_str,
        "merge_lora": merge_lora,
        "run_dirs": run_dirs,
        "cross_seed": summarize_across_seeds(seed_summaries, max_step_idx=8),
        "pooled": aggregate_records(pooled_records, max_step_idx=8),
        "per_seed": per_seed,
    }
    _atomic_write_text(out_json, json.dumps(report, indent=2))
    plot_step_exact_by_index(report, out_plot)
    return report


def main():
    args = parse_args()
    out_json = Path(args.out_json)
    out_plot = Path(args.out_plot)

    if args.merge_jsons:
        merge_seed_jsons([Path(p) for p in args.merge_jsons], out_json, out_plot)
        print(f"Merged {len(args.merge_jsons)} JSONs -> {out_json} & {out_plot}")
        return

    if args.from_json:
        report = json.loads(Path(args.from_json).read_text())
        plot_step_exact_by_index(report, out_plot)
        print(f"Re-plotted from {args.from_json} -> {out_plot}")
        return

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.dtype == "auto":
        if device.type == "cuda":
            use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if use_bf16 else torch.float16
            dtype_str = "bf16" if use_bf16 else "fp16"
        else:
            dtype = torch.float32
            dtype_str = "fp32"
    else:
        dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        dtype = dtype_map[args.dtype]
        dtype_str = args.dtype

    if device.type == "cpu" and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    splits = load_gsm8k_aug_splits(mode="cot", seed=0)
    test_examples = splits["test"]

    per_seed: Dict[str, object] = {}
    seed_summaries: List[Dict[str, object]] = []
    pooled_records: List[Dict[str, object]] = []

    for rdir_str in args.run_dirs:
        rdir = Path(rdir_str)
        print(f"\n[analyze] Evaluating {rdir} on {device} (dtype={dtype_str}, bs={args.batch_size})...", flush=True)
        records, elapsed = evaluate_run_per_example(
            run_dir=rdir,
            test_examples=test_examples,
            model_name=args.model_name,
            batch_size=args.batch_size,
            dtype=dtype,
            device=device,
            eval_teacher_forced=not args.skip_tf,
            merge_lora=args.merge_lora,
        )
        summary = aggregate_records(records, max_step_idx=8)
        summary["wall_clock_sec"] = elapsed
        per_seed[rdir.name] = {
            "summary": summary,
            "records": records,
        }
        seed_summaries.append(summary)
        pooled_records.extend(records)

        c_t = summary["conditioned_on_prob_all_steps"]["true"]
        c_f = summary["conditioned_on_prob_all_steps"]["false"]
        print(
            f"  [{rdir.name}] E2E={summary['overall']['e2e_answer_accuracy']*100:.2f}% "
            f"| ProbAllSteps={summary['overall']['prob_all_steps']*100:.2f}% "
            f"| E2E|True={c_t['e2e_answer_accuracy']*100:.2f}% ({c_t['e2e_correct_count']}/{c_t['count']}) "
            f"| E2E|False={c_f['e2e_answer_accuracy']*100:.2f}% ({c_f['e2e_correct_count']}/{c_f['count']}) "
            f"| {elapsed:.1f}s",
            flush=True,
        )

    report = {
        "model_name": args.model_name,
        "device": str(device),
        "dtype": dtype_str,
        "merge_lora": bool(args.merge_lora),
        "run_dirs": list(args.run_dirs),
        "cross_seed": summarize_across_seeds(seed_summaries, max_step_idx=8),
        "pooled": aggregate_records(pooled_records, max_step_idx=8),
        "per_seed": per_seed,
    }
    _atomic_write_text(out_json, json.dumps(report, indent=2))
    plot_step_exact_by_index(report, out_plot)
    print(f"\nSaved JSON -> {out_json}\nSaved Plot -> {out_plot}", flush=True)


if __name__ == "__main__":
    main()
