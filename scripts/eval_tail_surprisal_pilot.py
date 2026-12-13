"""Evaluate the s0 tail_surprisal pilot (Stage-2 two-stage + single-stage CoLaR controls)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    classify_chunk_role,
    surprisal_cache_filename,
    tokenize_steps_with_boundaries,
)
from dlm.eval.eval_phase2_suite import benchmark_bs1_latency
from dlm.eval.gsm8k_metrics import score_prediction
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_colar_codec_gen import CodecCoLaRDataset, load_frozen_codec
from dlm.train.train_phase2_colar import collate_qsa, extract_colar_pred_answer
from scripts.diagnose_route_b_12_4 import (
    _agg_chunk_bucket,
    _chunk_match_flags,
    build_compute_aware_chunks_with_meta,
    forward_tf_latents_and_stop_logits,
)


def _build_tail_chunks_with_meta(
    ex,
    tokenizer,
    store: SurprisalChunkStore,
    strategy: str,
    tau_tail: float,
    tau_setup: float,
    r_min: int,
    r_tail_max: int,
    r_max: int,
    is_nl: bool,
    max_cot_len: int,
) -> List[Dict[str, object]]:
    c_ids, spans, chunks, step_cuts, nlls = store.get_spans_and_chunks(
        ex.prompt,
        ex.steps,
        strategy=strategy,
        tau=tau_tail,
        r_min=r_min,
        r_max=r_max,
        is_nl=is_nl,
        tokenizer=tokenizer,
        tau_setup=tau_setup,
        r_tail_max=r_tail_max,
    )
    _, _, offsets, joined = tokenize_steps_with_boundaries(ex.steps, tokenizer, max_cot_len=max_cot_len, is_nl=is_nl)
    eq_chars = {m.start() for m in re.finditer(r"=", joined)}
    eq_cuts = {
        t_idx + 1
        for t_idx, (cs, ce) in enumerate(offsets)
        if t_idx + 1 < len(c_ids) and any(cs <= ch < ce for ch in eq_chars)
    }

    metas: List[Dict[str, object]] = []
    for j, ((a, b), ch_ids) in enumerate(zip(spans, chunks)):
        txt = tokenizer.decode(ch_ids, skip_special_tokens=True)
        role = classify_chunk_role(txt, (a, b), step_cuts, eq_cuts=eq_cuts, is_nl=is_nl)
        metas.append(
            {
                "chunk_idx": j,
                "token_ids": ch_ids,
                "token_len": len(ch_ids),
                "text": txt,
                "chunk_type": role,
                "start_tok_pos": a,
                "end_tok_pos": b,
                "cum_surprisal": float(sum(nlls[a:b])),
                "crosses_step": any(a < c < b for c in step_cuts),
            }
        )
    return metas


@torch.no_grad()
def audit_tail_stage2_run(
    run_dir: Path,
    codec_dir: Path,
    model_name: str,
    surprisal_cache_dir: Path,
    batch_size: int = 32,
    run_bs1: bool = True,
    max_examples: Optional[int] = None,
) -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    ckpt_p = run_dir / "colar_codec_gen_final.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ds_name = str(cfg.get("dataset", "gsm8k"))
    is_nl = ds_name == "gsm8k_nl"

    codec = load_frozen_codec(cfg["codec_ckpt"], device, dtype, model_name_override=model_name)
    c_strat = getattr(codec.cfg, "chunk_strategy", "fixed")
    is_surp = c_strat in ("step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal")

    splits = load_gsm8k_nl_splits(mode="cot", seed=0) if is_nl else load_gsm8k_aug_splits(mode="cot", seed=0)
    test_examples = list(splits["test"])
    if max_examples is not None:
        test_examples = test_examples[:max_examples]

    surprisal_store = None
    if is_surp:
        ds_tag = "gsm8k_nl" if bool(getattr(codec.cfg, "surprisal_is_nl", False)) else "gsm8k"
        stores = [
            SurprisalChunkStore.load(
                surprisal_cache_dir / surprisal_cache_filename(ds_tag, sp, int(codec.cfg.max_cot_len), ds_tag == "gsm8k_nl")
            )
            for sp in ("train", "validation", "test")
        ]
        surprisal_store = SurprisalChunkStore.merge(stores)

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

    mods = [m.strip() for m in str(cfg["target_modules"]).split(",") if m.strip()]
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
        surprisal_store=surprisal_store,
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()

    max_lat_fwd = int(cfg.get("max_n_latent_forward", 96 if is_nl else 64))
    eff_bs1_path = run_dir / "efficiency_bs1.json"
    if eff_bs1_path.exists():
        eff_bs1 = json.loads(eff_bs1_path.read_text())
    elif run_bs1:
        eff_bs1 = benchmark_bs1_latency(model, test_examples[:200], is_mtp=False, max_n_latent_forward=max_lat_fwd)
        eff_bs1_path.write_text(json.dumps(eff_bs1, indent=2))
    else:
        eff_bs1 = {}

    all_gold_meta: List[List[Dict[str, object]]] = []
    for ex in test_examples:
        if is_surp:
            metas = _build_tail_chunks_with_meta(
                ex,
                ctok,
                surprisal_store,
                strategy=c_strat,
                tau_tail=float(codec.cfg.surprisal_tau),
                tau_setup=float(getattr(codec.cfg, "surprisal_tau_setup", 40.0)),
                r_min=int(codec.cfg.r_min),
                r_tail_max=int(getattr(codec.cfg, "r_tail_max", 6)),
                r_max=int(codec.cfg.r_max),
                is_nl=bool(codec.cfg.surprisal_is_nl),
                max_cot_len=int(codec.cfg.max_cot_len),
            )
        else:
            metas = build_compute_aware_chunks_with_meta(
                ex.steps,
                ctok,
                c_expr=int(getattr(codec.cfg, "c_expr", 12)),
                c_res=int(getattr(codec.cfg, "c_res", 4)),
                max_cot_len=int(codec.cfg.max_cot_len),
            )
        all_gold_meta.append(metas)

    ds = CodecCoLaRDataset(test_examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    chunk_records: List[Dict[str, object]] = []
    problem_records: List[Dict[str, object]] = []
    idx_offset = 0

    for batch in loader:
        B = len(batch["question"])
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

        q_codec_texts = [ex.prompt for ex in batch["example"]]
        step_lists = [ex.steps for ex in batch["example"]]
        gold_z, tf_z, tf_mask, tf_stop_preds = forward_tf_latents_and_stop_logits(
            model, batch["question"], batch["steps"], batch["answer"], prompts=q_codec_texts, step_lists=step_lists
        )

        flat_fr, fr_counts = [], []
        flat_tf, flat_gold, tf_counts = [], [], []
        for b in range(B):
            n_fr = min(n_lat_list[b], z_seq.shape[1]) if z_seq.shape[1] > 0 else 0
            if n_fr > 0:
                flat_fr.append(codec.unstandardize(z_seq[b, :n_fr]))
            fr_counts.append(n_fr)
            n_tf = int(tf_mask[b].sum().item())
            if n_tf > 0:
                flat_tf.append(codec.unstandardize(tf_z[b, :n_tf]))
                flat_gold.append(codec.unstandardize(gold_z[b, :n_tf]))
            tf_counts.append(n_tf)

        fr_chunks_flat = codec.decode_chunk_ids_and_text(torch.cat(flat_fr, dim=0), ctok)[0] if flat_fr else []
        tf_chunks_flat = codec.decode_chunk_ids_and_text(torch.cat(flat_tf, dim=0), ctok)[0] if flat_tf else []
        gold_chunks_flat = codec.decode_chunk_ids_and_text(torch.cat(flat_gold, dim=0), ctok)[0] if flat_gold else []

        fr_off, tf_off = 0, 0
        for b, ex in enumerate(batch["example"]):
            ex_idx = idx_offset + b
            metas = all_gold_meta[ex_idx]
            n_gold = len(metas)
            n_fr = fr_counts[b]
            n_tf = tf_counts[b]

            fr_ids_list = fr_chunks_flat[fr_off : fr_off + n_fr]
            fr_off += n_fr
            tf_ids_list = tf_chunks_flat[tf_off : tf_off + n_tf]
            ceil_ids_list = gold_chunks_flat[tf_off : tf_off + n_tf]
            tf_off += n_tf

            fr_trace_str = ctok.decode([tid for ch in fr_ids_list for tid in ch], skip_special_tokens=True)
            ans_extracted = extract_colar_pred_answer(pred_strs[b])
            e2e_res = score_prediction(f"#### {ans_extracted}", ex.steps, ex.answer)
            fr_res = score_prediction(fr_trace_str, ex.steps, ex.answer)

            prefix_clean = True
            for j, meta in enumerate(metas):
                gold_ids = meta["token_ids"]
                gold_text = str(meta["text"])
                ctype = str(meta["chunk_type"])

                ceil_ids = ceil_ids_list[j]
                ceil_text = ctok.decode(ceil_ids, skip_special_tokens=True)
                ceil_flags = _chunk_match_flags(ceil_ids, gold_ids, ceil_text, gold_text, ctype)

                tf_ids = tf_ids_list[j]
                tf_text = ctok.decode(tf_ids, skip_special_tokens=True)
                tf_flags = _chunk_match_flags(tf_ids, gold_ids, tf_text, gold_text, ctype)

                fr_present = j < n_fr
                if fr_present:
                    fr_ids = fr_ids_list[j]
                    fr_text = ctok.decode(fr_ids, skip_special_tokens=True)
                    fr_flags = _chunk_match_flags(fr_ids, gold_ids, fr_text, gold_text, ctype)
                else:
                    fr_flags = {"tok_exact": False, "text_exact": False, "raw_text_exact": False, "val_exact": False}

                chunk_records.append(
                    {
                        "ex_idx": ex_idx,
                        "chunk_idx": j,
                        "chunk_type": ctype,
                        "token_len": meta["token_len"],
                        "ceil_tok_exact": ceil_flags["tok_exact"],
                        "ceil_text_exact": ceil_flags["text_exact"],
                        "tf_tok_exact": tf_flags["tok_exact"],
                        "tf_text_exact": tf_flags["text_exact"],
                        "tf_val_exact": tf_flags["val_exact"],
                        "fr_present": fr_present,
                        "fr_prefix_clean": prefix_clean,
                        "fr_tok_exact": fr_flags["tok_exact"],
                        "fr_text_exact": fr_flags["text_exact"],
                        "fr_val_exact": fr_flags["val_exact"],
                        "cum_surprisal": meta.get("cum_surprisal"),
                        "crosses_step": meta.get("crosses_step", False),
                    }
                )
                if not fr_flags["tok_exact"]:
                    prefix_clean = False

            stop_preds = tf_stop_preds[b]
            sep_id = model.thinking_separator_id
            tf_premature = any(tok_id == sep_id for tok_id in stop_preds[:-1]) if len(stop_preds) > 1 else False
            tf_end_ok = bool(stop_preds and stop_preds[-1] == sep_id)

            problem_records.append(
                {
                    "ex_idx": ex_idx,
                    "n_gold_latents": n_gold,
                    "n_pred_latents": n_lat_list[b],
                    "e2e_correct": bool(e2e_res.answer_correct),
                    "fr_trace_answer_correct": bool(fr_res.answer_correct),
                    "tf_premature_stop": tf_premature,
                    "tf_exact_end_stop": tf_end_ok and not tf_premature,
                }
            )
        idx_offset += B

    n_prob = len(problem_records)
    deltas = [int(p["n_pred_latents"]) - int(p["n_gold_latents"]) for p in problem_records]
    exact = [p for p in problem_records if int(p["n_pred_latents"]) == int(p["n_gold_latents"])]
    early = [p for p in problem_records if int(p["n_pred_latents"]) < int(p["n_gold_latents"])]
    late = [p for p in problem_records if int(p["n_pred_latents"]) > int(p["n_gold_latents"])]

    def _p_stat(sub):
        cnt = len(sub)
        return {
            "count": cnt,
            "fraction": cnt / max(1, n_prob),
            "e2e_acc": (sum(1 for p in sub if p["e2e_correct"]) / cnt) if cnt else None,
        }

    stop_horizon = {
        "n_problems": n_prob,
        "mean_n_gold": sum(int(p["n_gold_latents"]) for p in problem_records) / max(1, n_prob),
        "mean_n_pred": sum(int(p["n_pred_latents"]) for p in problem_records) / max(1, n_prob),
        "stop_error_rate": 1.0 - len(exact) / max(1, n_prob),
        "exact": _p_stat(exact),
        "early": _p_stat(early),
        "late": _p_stat(late),
        "mean_delta": sum(deltas) / max(1, n_prob),
        "mae_delta": sum(abs(d) for d in deltas) / max(1, n_prob),
        "tf_premature_stop_rate": sum(1 for p in problem_records if p["tf_premature_stop"]) / max(1, n_prob),
        "tf_exact_end_stop_rate": sum(1 for p in problem_records if p["tf_exact_end_stop"]) / max(1, n_prob),
    }

    by_length = {}
    for L in range(1, 13):
        sub_l = [c for c in chunk_records if int(c["token_len"]) == L]
        if sub_l:
            by_length[str(L)] = _agg_chunk_bucket(sub_l)
    by_length_bands = {
        "L_1_to_5": _agg_chunk_bucket([c for c in chunk_records if int(c["token_len"]) <= 5]),
        "L_6_to_12": _agg_chunk_bucket([c for c in chunk_records if 6 <= int(c["token_len"]) <= 12]),
        "L_ge_6": _agg_chunk_bucket([c for c in chunk_records if int(c["token_len"]) >= 6]),
    }

    roles = sorted({str(c["chunk_type"]) for c in chunk_records})
    by_role = {}
    for role in roles:
        sub_r = [c for c in chunk_records if c["chunk_type"] == role]
        by_role[role] = {
            "overall": _agg_chunk_bucket(sub_r),
            "L_ge_6": _agg_chunk_bucket([c for c in sub_r if int(c["token_len"]) >= 6]),
            "L_lt_6": _agg_chunk_bucket([c for c in sub_r if int(c["token_len"]) < 6]),
        }

    metrics_p = run_dir / (f"metrics_{ds_name}.json" if ds_name in ("gsm8k_nl", "prosqa", "prontoqa") else "metrics_gsm8k.json")
    metrics = json.loads(metrics_p.read_text()) if metrics_p.exists() else {}
    ood_p = run_dir / "metrics_ood.json"
    ood = json.loads(ood_p.read_text()) if ood_p.exists() else {}
    c_met_p = codec_dir / "codec_metrics.json"
    c_met = json.loads(c_met_p.read_text()) if c_met_p.exists() else {}

    report = {
        "run_dir": str(run_dir),
        "codec_dir": str(codec_dir),
        "dataset": ds_name,
        "chunk_strategy": c_strat,
        "surprisal_tau": getattr(codec.cfg, "surprisal_tau", None),
        "surprisal_tau_setup": getattr(codec.cfg, "surprisal_tau_setup", None),
        "r_min": getattr(codec.cfg, "r_min", None),
        "r_tail_max": getattr(codec.cfg, "r_tail_max", None),
        "r_max": getattr(codec.cfg, "r_max", None),
        "k_pool_queries": getattr(codec.cfg, "k_pool_queries", None),
        "standard_metrics": {
            "e2e_ans": metrics.get("answer_accuracy"),
            "dev_recon_ceiling": c_met.get("dev_ceiling", {}).get("step_exact_accuracy"),
            "test_recon_ceiling": c_met.get("test_ceiling", {}).get("step_exact_accuracy"),
            "tf_step": metrics.get("teacher_forced_trace", {}).get("step_exact_accuracy"),
            "fr_step": metrics.get("codec_decoded_trace", {}).get("step_exact_accuracy"),
            "step_full_decod": metrics.get("decodability", {}).get("full_step_decodability"),
            "prob_all_steps": metrics.get("decodability", {}).get("problem_full_step_decodability"),
            "valid_step": metrics.get("decodability", {}).get("valid_step_rate"),
            "mean_n_latents": metrics.get("mean_n_latent_forward"),
            "kv_kb": eff_bs1.get("mean_kv_kb", metrics.get("mean_kv_kb")),
            "bs1_ms_per_ex": eff_bs1.get("ms_per_sample"),
            "batch_ms_per_ex": metrics.get("ms_per_sample"),
            "svamp": ood.get("svamp", {}).get("answer_accuracy"),
            "gsm_hard": ood.get("gsm_hard", {}).get("answer_accuracy"),
            "multiarith": ood.get("multiarith", {}).get("answer_accuracy"),
        },
        "diagnostic_decision_metrics": {
            "stop_horizon": stop_horizon,
            "chunk_overall": _agg_chunk_bucket(chunk_records),
            "chunk_by_length": by_length,
            "chunk_by_length_bands": by_length_bands,
            "chunk_by_role": by_role,
            "cross_step_chunk_rate": sum(1 for c in chunk_records if c["crosses_step"]) / max(1, len(chunk_records)),
        },
    }
    del model, llm, base, codec
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def collect_colar_control_report(run_dir: Path, dataset: str) -> Optional[Dict[str, object]]:
    metrics_p = run_dir / ("metrics_gsm8k_nl.json" if dataset == "gsm8k_nl" else "metrics_gsm8k.json")
    if not metrics_p.exists():
        return None
    metrics = json.loads(metrics_p.read_text())
    ood_p = run_dir / "metrics_ood.json"
    ood = json.loads(ood_p.read_text()) if ood_p.exists() else {}
    eff_p = run_dir / "efficiency_bs1.json"
    eff = json.loads(eff_p.read_text()) if eff_p.exists() else {}
    probe_p = run_dir / "probe_decomposition.json"
    probe = json.loads(probe_p.read_text()) if probe_p.exists() else {}
    ed = probe.get("error_decomposition", {})
    fd = probe.get("free_running_decodability", {})
    return {
        "run_dir": str(run_dir),
        "dataset": dataset,
        "standard_metrics": {
            "e2e_ans": metrics.get("answer_accuracy"),
            "test_recon_ceiling": ed.get("ceiling_step"),
            "tf_step": ed.get("tf_step"),
            "fr_step": ed.get("fr_step"),
            "step_full_decod": fd.get("full_step_decodability"),
            "prob_all_steps": fd.get("problem_full_step_decodability"),
            "valid_step": fd.get("valid_step_rate"),
            "mean_n_latents": metrics.get("mean_n_latent_forward"),
            "kv_kb": eff.get("mean_kv_kb", metrics.get("mean_kv_kb")),
            "bs1_ms_per_ex": eff.get("ms_per_sample"),
            "batch_ms_per_ex": metrics.get("ms_per_sample"),
            "svamp": ood.get("svamp", {}).get("answer_accuracy"),
            "gsm_hard": ood.get("gsm_hard", {}).get("answer_accuracy"),
            "multiarith": ood.get("multiarith", {}).get("answer_accuracy"),
        },
        "probe_decomposition": probe,
    }


def format_tail_report(stage2_reports: Dict[str, Dict[str, object]], colar_reports: Dict[str, Dict[str, object]]) -> str:
    lines = [
        "======================================================================================================================",
        " Atomic-Word + Tail-Commit Surprisal (tail_surprisal) Pilot (s0, 3 Epochs, 7-mod LoRA, Llama-3.2-1B-Instruct)",
        "======================================================================================================================",
        "Reference Locked 3-epoch Route B (12/4): 3-seed mean E2E=35.86±0.46%, ProbAllSteps=13.62±0.52%, #L=6.45",
        "",
        f"{'System':<36s} | {'E2E':>6s} | {'Ceil':>6s} | {'TFStp':>6s} | {'FRStp':>6s} | {'FullD':>6s} | {'ProbA':>6s} | {'Valid':>6s} | {'#L':>5s} | {'KV(KB)':>7s} | {'bs1(ms)':>7s} | {'SVAMP':>6s} | {'Hard':>6s} | {'Multi':>6s}",
        "-" * 145,
    ]
    all_items = list(stage2_reports.items()) + list(colar_reports.items())
    for label, rep in all_items:
        m = rep["standard_metrics"]
        def _pct(v): return f"{v*100:5.2f}%" if v is not None else "   N/A"
        def _flt(v, fmt): return f"{v:{fmt}}" if v is not None else "  N/A"
        lines.append(
            f"{label:<36s} | {_pct(m['e2e_ans']):>6s} | {_pct(m['test_recon_ceiling']):>6s} | "
            f"{_pct(m['tf_step']):>6s} | {_pct(m['fr_step']):>6s} | {_pct(m['step_full_decod']):>6s} | "
            f"{_pct(m['prob_all_steps']):>6s} | {_pct(m['valid_step']):>6s} | "
            f"{_flt(m['mean_n_latents'], '5.2f'):>5s} | {_flt(m['kv_kb'], '7.1f'):>7s} | {_flt(m['bs1_ms_per_ex'], '7.1f'):>7s} | "
            f"{_pct(m.get('svamp')):>6s} | {_pct(m.get('gsm_hard')):>6s} | {_pct(m.get('multiarith')):>6s}"
        )

    lines.extend(["", "--- Stage-2 Stop-Horizon & Chunk-Role Breakdown ---"])
    for label, rep in stage2_reports.items():
        d = rep["diagnostic_decision_metrics"]
        sh = d["stop_horizon"]
        ov = d["chunk_overall"]
        lines.append(
            f"[{label}] cross_step={d['cross_step_chunk_rate']*100:.2f}% | StopErr={sh['stop_error_rate']*100:.2f}% "
            f"(Exact={sh['exact']['fraction']*100:.2f}%, Early={sh['early']['fraction']*100:.2f}%, Late={sh['late']['fraction']*100:.2f}%) | "
            f"All(n={ov['n']}): Ceil={ov['ceiling_tok_acc']*100:.2f}% TF={ov['tf_tok_acc']*100:.2f}% FR-clean={(ov['fr_prefix_clean_tok_acc'] or 0)*100:.2f}%"
        )
        for role, r_blk in d["chunk_by_role"].items():
            ro = r_blk["overall"]
            lines.append(
                f"  role={role:<12s} (n={ro['n']:4d}): Ceil={ro['ceiling_tok_acc']*100:5.2f}% | "
                f"TF={ro['tf_tok_acc']*100:5.2f}% | FR-clean={(ro['fr_prefix_clean_tok_acc'] or 0)*100:5.2f}%"
            )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Evaluate s0 tail_surprisal pilot across Aug and NL")
    p.add_argument("--model-name", default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct")
    p.add_argument("--surprisal-cache-dir", default="outputs/surprisal_cache_tail")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--skip-bs1", action="store_true")
    p.add_argument("--out-json", default="outputs/tail_surprisal_pilot_s0.json")
    p.add_argument("--out-txt", default="outputs/tail_surprisal_pilot_s0.txt")
    p.add_argument("--route-b-gen-dir", default="outputs/m2_compute_aware_gen_b12_4_s0")
    p.add_argument("--route-b-codec-dir", default="outputs/m2_compute_aware_b12_4_s0")
    p.add_argument("--tail-aug-gen-dir", default="outputs/tail_surp_s2_aug_s0")
    p.add_argument("--tail-aug-codec-dir", default="outputs/tail_surp_s1_aug_s0")
    p.add_argument("--tail-nl-gen-dir", default="outputs/tail_surp_s2_nl_s0")
    p.add_argument("--tail-nl-codec-dir", default="outputs/tail_surp_s1_nl_s0")
    p.add_argument("--colar-tail-aug-dir", default="outputs/colar_tail_surp_aug_s0")
    p.add_argument("--colar-tail-nl-dir", default="outputs/colar_tail_surp_nl_s0")
    args = p.parse_args()

    stage2_candidates = [
        ("Route B (12/4, 3ep s0)", Path(args.route_b_gen_dir), Path(args.route_b_codec_dir)),
        ("Tail Surprisal Stage-2 (Aug, s0)", Path(args.tail_aug_gen_dir), Path(args.tail_aug_codec_dir)),
        ("Tail Surprisal Stage-2 (NL, s0)", Path(args.tail_nl_gen_dir), Path(args.tail_nl_codec_dir)),
    ]
    stage2_reports: Dict[str, Dict[str, object]] = {}
    for label, gen_d, cod_d in stage2_candidates:
        if not (gen_d / "colar_codec_gen_final.pt").exists():
            print(f"[skip] {label}: missing {gen_d / 'colar_codec_gen_final.pt'}", flush=True)
            continue
        print(f"[auditing] {label}...", flush=True)
        stage2_reports[label] = audit_tail_stage2_run(
            gen_d,
            cod_d,
            model_name=args.model_name,
            surprisal_cache_dir=Path(args.surprisal_cache_dir),
            batch_size=args.batch_size,
            run_bs1=(not args.skip_bs1),
            max_examples=args.max_examples,
        )

    colar_reports: Dict[str, Dict[str, object]] = {}
    for label, cdir, ds_n in (
        ("CoLaR + Tail Surprisal (Aug, s0)", Path(args.colar_tail_aug_dir), "gsm8k"),
        ("CoLaR + Tail Surprisal (NL, s0)", Path(args.colar_tail_nl_dir), "gsm8k_nl"),
    ):
        rep = collect_colar_control_report(cdir, ds_n)
        if rep is None:
            print(f"[skip] {label}: missing metrics in {cdir}", flush=True)
        else:
            colar_reports[label] = rep

    payload = {
        "reference_3seed_route_b_3ep": {
            "e2e_ans_mean": 0.3586,
            "e2e_ans_std": 0.0046,
            "prob_all_steps_mean": 0.1362,
            "prob_all_steps_std": 0.0052,
            "mean_n_latents": 6.45,
        },
        "stage2_runs": stage2_reports,
        "colar_controls": colar_reports,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    txt = format_tail_report(stage2_reports, colar_reports)
    Path(args.out_txt).write_text(txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
