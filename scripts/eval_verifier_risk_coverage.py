"""Read-only verifier risk-coverage, CoT cascade, and high-temperature BoN eval on Route B (12/4)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.eval.gsm8k_metrics import summarize_decodability
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.phase2_colar import get_position_ids_from_attention_mask
from dlm.train.train_colar_codec_gen import CodecCoLaRDataset, load_frozen_codec
from dlm.train.train_phase2_colar import collate_qsa
from scripts.eval_verifier_bon import aggregate_bon_metrics, score_rollout_trace

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

# Logged 3-seed M3 10-epoch baselines on GSM8K-Aug Test (n=1,319) from
# outputs/cot_rescore_fixed_regex/summary.json and outputs/m3_gsm8k_bs1_a100_matched.json (c0019 A100 BF16).
LOGGED_COT_SFT_ACC = 0.5679  # raw mean 0.5678544351781653
LOGGED_COT_SFT_LAT_MS = 695.8  # raw mean 695.7678 ms/ex
LOGGED_COT_SFT_KV_KB = 2987.5  # raw mean 2987.52 KB
LOGGED_ROUTE_B_ACC = 0.4200
LOGGED_ROUTE_B_LAT_MS = 267.4  # raw mean 267.4248 ms/ex
LOGGED_ROUTE_B_KV_KB = 2626.7  # raw mean 2626.72 KB

DEFAULT_THRESHOLDS: Tuple[Tuple[str, Callable[[Dict[str, object]], bool]], ...] = (
    ("all", lambda r: True),
    ("valid_frac_ge_0.50", lambda r: int(r["n_pred_steps"]) > 0 and float(r["valid_step_frac"]) >= 0.50 - 1e-12),
    ("valid_frac_ge_0.75", lambda r: int(r["n_pred_steps"]) > 0 and float(r["valid_step_frac"]) >= 0.75 - 1e-12),
    ("valid_frac_eq_1.00", lambda r: bool(r["is_all_valid"])),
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


@torch.no_grad()
def latent_generate_with_answer_temp(
    model: CodecTargetCoLaR,
    questions: List[str],
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
    latent_temperature: float = 0.0,
    do_sample_answer: bool = False,
    answer_temperature: float = 0.7,
    answer_top_p: float = 0.9,
    greedy_eol: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mirror CodecTargetCoLaR.latent_generate without mutating dlm/, adding answer_temperature."""
    if not do_sample_answer:
        return model.latent_generate(
            questions=questions,
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=latent_temperature,
            do_sample_answer=False,
            greedy_eol=greedy_eol,
            return_latent_info=True,
        )

    B = len(questions)
    device = next(model.llm.parameters()).device
    emb_layer = model.llm.get_input_embeddings()
    dtype = emb_layer.weight.dtype

    suffix = model.speed_template.format(model.R) + model.thinking_separator
    q_texts = [model.question_template.format(q) + suffix for q in questions]
    q_ids, q_mask = model._prepare_texts(q_texts, padding_side="left")
    q_pos = get_position_ids_from_attention_mask(q_mask)
    q_embeds = emb_layer(q_ids)

    was_use_cache = getattr(model.llm.config, "use_cache", False)
    model.llm.config.use_cache = True
    try:
        outputs = model.llm(
            inputs_embeds=q_embeds,
            attention_mask=q_mask,
            position_ids=q_pos,
            use_cache=True,
            output_hidden_states=True,
        )
        all_inputs_embeds = [q_embeds]
        all_z_latents: List[torch.Tensor] = []
        all_attention_mask = q_mask
        current_pos = q_pos[:, -1:]
        past_key_values = outputs.past_key_values
        is_done = torch.zeros((B, 1), device=device, dtype=torch.bool)
        n_latent_forward = torch.zeros((B, 1), device=device, dtype=torch.long)

        for _ in range(max_n_latent_forward):
            h_last = outputs.hidden_states[-1][:, -1:, :].float()
            dist = model.latent_policy(h_last, temperature=max(latent_temperature, 1e-6))
            z_next = dist.mean if latent_temperature == 0.0 else dist.rsample()
            if model.residual_colar:
                lat_embed = (z_next * model.embeds_std).to(dtype)
            else:
                lat_embed = model.codec_in_proj(z_next.to(model.codec_in_proj.weight.dtype)).to(dtype)

            all_inputs_embeds.append(lat_embed)
            all_z_latents.append(z_next)
            not_done_long = (~is_done).long()
            all_attention_mask = torch.cat([all_attention_mask, not_done_long], dim=1)
            current_pos = current_pos + not_done_long
            n_latent_forward += not_done_long

            outputs = model.llm(
                inputs_embeds=lat_embed,
                attention_mask=all_attention_mask,
                position_ids=current_pos,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
            )
            past_key_values = outputs.past_key_values

            last_logits = outputs.logits[:, -1]
            if greedy_eol:
                next_tok = last_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(last_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

            is_done = is_done | (next_tok == model.thinking_separator_id)
            if is_done.all():
                break

        sep_ids = torch.full((B, 1), model.thinking_separator_id, device=device, dtype=torch.long)
        sep_emb = emb_layer(sep_ids)
        raw_embeds = torch.cat(all_inputs_embeds, dim=1)
        H = raw_embeds.shape[-1]

        compact_rows, compact_masks = [], []
        for b in range(B):
            active = raw_embeds[b][all_attention_mask[b] == 1]
            compact_rows.append(torch.cat([active, sep_emb[b]], dim=0))
        max_compact_len = max(r.shape[0] for r in compact_rows)
        padded_rows = []
        for r in compact_rows:
            pad_n = max_compact_len - r.shape[0]
            if pad_n > 0:
                padded_rows.append(torch.cat([torch.zeros((pad_n, H), device=device, dtype=dtype), r], dim=0))
                compact_masks.append(
                    torch.cat(
                        [torch.zeros(pad_n, device=device, dtype=torch.long), torch.ones(r.shape[0], device=device, dtype=torch.long)],
                        dim=0,
                    )
                )
            else:
                padded_rows.append(r)
                compact_masks.append(torch.ones(r.shape[0], device=device, dtype=torch.long))
        full_embeds = torch.stack(padded_rows, dim=0)
        compact_mask = torch.stack(compact_masks, dim=0)

        pred_ids = model.llm.generate(
            inputs_embeds=full_embeds,
            attention_mask=compact_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=answer_top_p,
            temperature=answer_temperature,
            pad_token_id=model.tokenizer.pad_token_id,
            eos_token_id=model.tokenizer.eos_token_id,
        )
        z_seq = (
            torch.cat(all_z_latents, dim=1)
            if all_z_latents
            else torch.zeros((B, 0, model.d_z), device=device, dtype=torch.float32)
        )
        kv_cot_lens = compact_mask.sum(dim=1)
        return pred_ids, n_latent_forward, z_seq, kv_cot_lens
    finally:
        model.llm.config.use_cache = was_use_cache


@torch.no_grad()
def run_rollout_pass_extended(
    model: CodecTargetCoLaR,
    examples: Sequence[object],
    batch_size: int = 32,
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
    latent_temperature: float = 0.0,
    do_sample_answer: bool = False,
    answer_temperature: float = 0.7,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], float]:
    """Run one rollout pass and decode intermediate latents via frozen codec."""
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
        pred_ids, n_lat, z_seq, _ = latent_generate_with_answer_temp(
            model,
            questions=batch["question"],
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=latent_temperature,
            do_sample_answer=do_sample_answer,
            answer_temperature=answer_temperature,
            greedy_eol=True,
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


def compute_risk_coverage_and_cascade(
    rollouts: Sequence[Dict[str, object]],
    cot_acc: float = LOGGED_COT_SFT_ACC,
    cot_lat_ms: float = LOGGED_COT_SFT_LAT_MS,
    cot_kv_kb: float = LOGGED_COT_SFT_KV_KB,
    rb_lat_ms: float = LOGGED_ROUTE_B_LAT_MS,
    rb_kv_kb: float = LOGGED_ROUTE_B_KV_KB,
) -> Dict[str, object]:
    """Compute selective accuracy/coverage and Route B -> CoT SFT cascade metrics."""
    n_total = max(1, len(rollouts))
    tot_pred_steps = sum(int(r["n_pred_steps"]) for r in rollouts)
    tot_valid_steps = sum(int(r["n_valid_steps"]) for r in rollouts)
    dec_sum = summarize_decodability([r["dec_record"] for r in rollouts])

    overall = {
        "n": len(rollouts),
        "answer_accuracy": sum(1 for r in rollouts if r["e2e_correct"]) / n_total,
        "valid_step_rate": (tot_valid_steps / tot_pred_steps) if tot_pred_steps > 0 else 0.0,
        "all_valid_trace_rate": sum(1 for r in rollouts if r["is_all_valid"]) / n_total,
        "step_full_decodability": dec_sum["full_step_decodability"],
        "prob_all_steps": dec_sum["problem_full_step_decodability"],
        "mean_n_latent_forward": sum(int(r["n_latents"]) for r in rollouts) / n_total,
    }

    thresholds: Dict[str, Dict[str, float]] = {}
    for name, pred_fn in DEFAULT_THRESHOLDS:
        accepted = [r for r in rollouts if pred_fn(r)]
        rejected = [r for r in rollouts if not pred_fn(r)]
        n_acc = len(accepted)
        n_rej = len(rejected)
        coverage = n_acc / n_total
        escalation_rate = 1.0 - coverage
        sel_acc = (sum(1 for r in accepted if r["e2e_correct"]) / n_acc) if n_acc > 0 else 0.0
        sel_risk = (1.0 - sel_acc) if n_acc > 0 else 0.0
        rej_rb_acc = (sum(1 for r in rejected if r["e2e_correct"]) / n_rej) if n_rej > 0 else 0.0

        # Sequential Route B -> CoT SFT cascade: Route B always runs first; escalated examples also run CoT SFT.
        expected_acc = coverage * sel_acc + escalation_rate * cot_acc
        cascade_lat_ms = rb_lat_ms + escalation_rate * cot_lat_ms
        weighted_lat_ms = coverage * rb_lat_ms + escalation_rate * cot_lat_ms
        expected_kv_kb = coverage * rb_kv_kb + escalation_rate * cot_kv_kb

        thresholds[name] = {
            "n_accepted": n_acc,
            "n_escalated": n_rej,
            "coverage": coverage,
            "escalation_rate": escalation_rate,
            "selective_accuracy": sel_acc,
            "selective_risk": sel_risk,
            "rejected_route_b_accuracy": rej_rb_acc,
            "hybrid_expected_accuracy": expected_acc,
            "hybrid_cascade_latency_ms": cascade_lat_ms,
            "hybrid_weighted_latency_ms": weighted_lat_ms,
            "hybrid_expected_kv_kb": expected_kv_kb,
            "speedup_vs_cot": cot_lat_ms / max(cascade_lat_ms, 1e-9),
            "acc_gain_vs_route_b": expected_acc - overall["answer_accuracy"],
            "acc_gap_to_cot": expected_acc - cot_acc,
        }

    return {"overall": overall, "thresholds": thresholds}


def aggregate_three_seed_risk_coverage(
    per_seed_reports: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    """Aggregate Part 1 risk-coverage and cascade metrics across training seeds (ddof=1)."""
    overall_keys = list(per_seed_reports[0]["overall"].keys())
    overall_agg = {
        k: _mean_std([float(rep["overall"][k]) for rep in per_seed_reports])
        for k in overall_keys
        if k != "n"
    }
    thresh_agg: Dict[str, Dict[str, Dict[str, float]]] = {}
    for t_name in per_seed_reports[0]["thresholds"].keys():
        m_keys = list(per_seed_reports[0]["thresholds"][t_name].keys())
        thresh_agg[t_name] = {
            mk: _mean_std([float(rep["thresholds"][t_name][mk]) for rep in per_seed_reports])
            for mk in m_keys
        }
    return {"n_seeds": len(per_seed_reports), "overall": overall_agg, "thresholds": thresh_agg}


def summarize_rollout_diversity(
    stochastic_rollouts_per_ex: Sequence[Sequence[Dict[str, object]]],
) -> Dict[str, float]:
    """Measure answer diversity and raw per-rollout quality across N stochastic candidates."""
    n_ex = max(1, len(stochastic_rollouts_per_ex))
    flat = [r for rs in stochastic_rollouts_per_ex for r in rs]
    n_flat = max(1, len(flat))
    tot_pred_steps = sum(int(r["n_pred_steps"]) for r in flat)
    tot_valid_steps = sum(int(r["n_valid_steps"]) for r in flat)

    uniq_all: List[int] = []
    uniq_valid: List[int] = []
    multi_ans_frac = 0
    for rs in stochastic_rollouts_per_ex:
        keys = {str(r["ans_key"]) for r in rs if str(r["ans_key"]) != ""}
        vkeys = {str(r["ans_key"]) for r in rs if r["is_all_valid"] and str(r["ans_key"]) != ""}
        uniq_all.append(len(keys))
        uniq_valid.append(len(vkeys))
        if len(keys) > 1:
            multi_ans_frac += 1

    return {
        "mean_rollout_e2e_acc": sum(1 for r in flat if r["e2e_correct"]) / n_flat,
        "mean_rollout_valid_step_rate": (tot_valid_steps / tot_pred_steps) if tot_pred_steps > 0 else 0.0,
        "mean_rollout_all_valid_rate": sum(1 for r in flat if r["is_all_valid"]) / n_flat,
        "mean_unique_answers": sum(uniq_all) / n_ex,
        "mean_unique_valid_answers": sum(uniq_valid) / n_ex,
        "frac_examples_gt1_unique_ans": multi_ans_frac / n_ex,
    }


def load_route_b_model(
    run_dir: Path,
    model_name: str,
    device: torch.device,
    dtype,
) -> Tuple[CodecTargetCoLaR, dict]:
    """Read-only load of a locked Route B Stage-2 checkpoint and its frozen Stage-1 codec."""
    from peft import LoraConfig, TaskType, get_peft_model

    ck = torch.load(run_dir / "colar_codec_gen_final.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]

    codec = load_frozen_codec(cfg["codec_ckpt"], device, dtype, model_name_override=model_name)
    ctok = _load_tokenizer(model_name, add_pad=False)
    tok = _load_tokenizer(model_name, add_pad=True)

    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    base.resize_token_embeddings(len(tok))
    base.config.use_cache = False
    base.generation_config.pad_token_id = tok.pad_token_id
    base.generation_config.eos_token_id = tok.eos_token_id

    mods = [
        m.strip()
        for m in str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")).split(",")
        if m.strip()
    ]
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
    return model, cfg


def _load_tokenizer(model_name: str, add_pad: bool):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if add_pad:
        tok.add_special_tokens({"pad_token": "[PAD]"})
    elif tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def format_report(report: Dict[str, object]) -> str:
    lines: List[str] = [
        "=" * 118,
        " Route B (12/4, 10-ep) Verifier Risk-Coverage, CoT SFT Cascade & High-Temp BoN Report (GSM8K-Aug Test n=1,319)",
        "=" * 118,
        "",
        "--- Part 1: Per-Seed Greedy (N=1) Overall & Verifier-Gated Selective Prediction ---",
        f"{'Seed':<6s} | {'E2E':>7s} | {'ValidStep':>9s} | {'AllValid':>8s} | {'StepFullD':>9s} | {'ProbAll':>8s} | {'#L':>5s} | {'Acc@1.00 (Cov)':>17s} | {'Acc@0.75 (Cov)':>17s} | {'Acc@0.50 (Cov)':>17s}",
        "-" * 118,
    ]
    p1 = report["part1_risk_coverage"]
    for s_tag, s_blk in p1["per_seed"].items():
        ov = s_blk["overall"]
        th = s_blk["thresholds"]
        def _ac(k):
            t = th[k]
            return f"{t['selective_accuracy']*100:5.2f}% ({t['coverage']*100:5.2f}%)"
        lines.append(
            f"{s_tag:<6s} | {ov['answer_accuracy']*100:6.2f}% | {ov['valid_step_rate']*100:8.2f}% | {ov['all_valid_trace_rate']*100:7.2f}% | "
            f"{ov['step_full_decodability']*100:8.2f}% | {ov['prob_all_steps']*100:7.2f}% | {ov['mean_n_latent_forward']:5.2f} | "
            f"{_ac('valid_frac_eq_1.00'):>17s} | {_ac('valid_frac_ge_0.75'):>17s} | {_ac('valid_frac_ge_0.50'):>17s}"
        )

    agg = p1["three_seed_summary"]
    ov_a = agg["overall"]
    lines.append("-" * 118)
    lines.append(
        f"3-Seed Mean±Std: E2E={ov_a['answer_accuracy']['mean']*100:.2f}±{ov_a['answer_accuracy']['std']*100:.2f}% | "
        f"ValidStep={ov_a['valid_step_rate']['mean']*100:.2f}±{ov_a['valid_step_rate']['std']*100:.2f}% | "
        f"AllValid={ov_a['all_valid_trace_rate']['mean']*100:.2f}±{ov_a['all_valid_trace_rate']['std']*100:.2f}% | "
        f"StepFullD={ov_a['step_full_decodability']['mean']*100:.2f}±{ov_a['step_full_decodability']['std']*100:.2f}% | "
        f"ProbAll={ov_a['prob_all_steps']['mean']*100:.2f}±{ov_a['prob_all_steps']['std']*100:.2f}%"
    )
    lines.append("")
    lines.append(
        f"--- Part 1b: 3-Seed Selective Risk-Coverage & Route B -> CoT SFT Cascade "
        f"(RB={LOGGED_ROUTE_B_ACC*100:.2f}%, {LOGGED_ROUTE_B_LAT_MS:.1f}ms, {LOGGED_ROUTE_B_KV_KB:.1f}KB vs "
        f"CoT={LOGGED_COT_SFT_ACC*100:.2f}%, {LOGGED_COT_SFT_LAT_MS:.1f}ms, {LOGGED_COT_SFT_KV_KB:.1f}KB) ---"
    )
    lines.append(
        f"{'Threshold':<20s} | {'Coverage':>13s} | {'Sel Acc':>13s} | {'Rej RB Acc':>13s} | {'Cascade Acc':>13s} | {'Cascade ms/ex':>15s} | {'Speedup':>7s} | {'Exp KV (KB)':>14s}"
    )
    lines.append("-" * 118)
    for t_name in ("all", "valid_frac_ge_0.50", "valid_frac_ge_0.75", "valid_frac_eq_1.00"):
        tb = agg["thresholds"][t_name]
        def _ms(k, scale=1.0):
            return f"{tb[k]['mean']*scale:5.2f}±{tb[k]['std']*scale:4.2f}"
        lines.append(
            f"{t_name:<20s} | {_ms('coverage', 100):>12s}% | {_ms('selective_accuracy', 100):>12s}% | "
            f"{_ms('rejected_route_b_accuracy', 100):>12s}% | {_ms('hybrid_expected_accuracy', 100):>12s}% | "
            f"{tb['hybrid_cascade_latency_ms']['mean']:6.1f}±{tb['hybrid_cascade_latency_ms']['std']:4.1f}    | "
            f"{tb['speedup_vs_cot']['mean']:5.2f}x  | {tb['hybrid_expected_kv_kb']['mean']:6.1f}±{tb['hybrid_expected_kv_kb']['std']:4.1f}"
        )

    lines.append("")
    lines.append(
        f"--- Part 2: High-Temp Best-of-N Sanity Check on s0 (do_sample_answer=True, answer_temp={report['part2_high_temp_bon']['answer_temperature']}, seed={report['part2_high_temp_bon']['eval_seed']}) ---"
    )
    lines.append(
        f"{'LatTemp':>7s} | {'Pass@1':>7s} | {'Pass@4':>7s} | {'Pass@8':>7s} | {'UnwMaj@4':>8s} | {'VerMaj@4':>8s} | {'UnwMaj@8':>8s} | {'VerMaj@8':>8s} | {'RollAcc':>7s} | {'RollVal':>7s} | {'UniqAns@8':>9s} | {'Gt1Ans%':>7s}"
    )
    lines.append("-" * 118)
    s0_key = next(iter(p1["per_seed"].keys()))
    s0_ov = p1["per_seed"][s0_key]["overall"]
    lines.append(
        f"{'0.0(G)':>7s} | {s0_ov['answer_accuracy']*100:6.2f}% | {'   N/A ':>7s} | {'   N/A ':>7s} | "
        f"{'    N/A ':>8s} | {'    N/A ':>8s} | {'    N/A ':>8s} | {'    N/A ':>8s} | "
        f"{s0_ov['answer_accuracy']*100:6.2f}% | {s0_ov['valid_step_rate']*100:6.2f}% | {'    1.000':>9s} | {'  0.00%':>7s}"
    )
    for t_key, tb in report["part2_high_temp_bon"]["by_latent_temp"].items():
        m = tb["metrics"]["by_n"]
        div = tb["diversity"]
        lines.append(
            f"{t_key:>7s} | {m['1']['pass_at_n']*100:6.2f}% | {m['4']['pass_at_n']*100:6.2f}% | {m['8']['pass_at_n']*100:6.2f}% | "
            f"{m['4']['unweighted_maj']['answer_accuracy']*100:7.2f}% | {m['4']['verifier_filtered_maj']['answer_accuracy']*100:7.2f}% | "
            f"{m['8']['unweighted_maj']['answer_accuracy']*100:7.2f}% | {m['8']['verifier_filtered_maj']['answer_accuracy']*100:7.2f}% | "
            f"{div['mean_rollout_e2e_acc']*100:6.2f}% | {div['mean_rollout_valid_step_rate']*100:6.2f}% | "
            f"{div['mean_unique_answers']:9.3f} | {div['frac_examples_gt1_unique_ans']*100:6.2f}%"
        )
    lines.append("=" * 118)
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Route B Verifier Risk-Coverage, CoT Cascade & High-Temp BoN")
    p.add_argument(
        "--run-dirs",
        nargs="+",
        default=[
            "outputs/m3_route_b_10ep_s0",
            "outputs/m3_route_b_10ep_s1",
            "outputs/m3_route_b_10ep_s2",
        ],
    )
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--latent-temps", type=float, nargs="+", default=[3.0, 5.0, 10.0])
    p.add_argument("--answer-temperature", type=float, default=0.7)
    p.add_argument("--n-values", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument(
        "--out-json",
        required=True,
        default=None,
        help="Output JSON path (required; avoids silently overwriting legacy stale outputs/route_b_verifier_risk_coverage.json).",
    )
    p.add_argument(
        "--out-txt",
        required=True,
        default=None,
        help="Output text report path (required; avoids silently overwriting legacy stale outputs/route_b_verifier_risk_coverage.txt).",
    )
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    splits = load_gsm8k_aug_splits(mode="cot", seed=0)
    test_exs = list(splits["test"])
    if args.max_examples is not None:
        test_exs = test_exs[: args.max_examples]

    n_sorted = sorted(set(args.n_values))
    n_max = max(n_sorted)

    per_seed_reports: Dict[str, Dict[str, object]] = {}
    part2_by_temp: Dict[str, Dict[str, object]] = {}

    for idx_s, rd_str in enumerate(args.run_dirs):
        run_dir = Path(rd_str)
        seed_tag = f"s{idx_s}" if not run_dir.name.split("_")[-1].startswith("s") else run_dir.name.split("_")[-1]
        print(f"[risk-cov] Loading {run_dir} ({seed_tag}) on {device} ({dtype})...", flush=True)
        model, cfg = load_route_b_model(run_dir, args.model_name, device=device, dtype=dtype)
        max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))

        greedy_rollouts, greedy_sec = run_rollout_pass_extended(
            model,
            test_exs,
            batch_size=args.batch_size,
            max_n_latent_forward=max_lat_fwd,
            max_new_tokens=args.max_new_tokens,
            latent_temperature=0.0,
            do_sample_answer=False,
        )
        rc_rep = compute_risk_coverage_and_cascade(greedy_rollouts)
        rc_rep["wall_clock_sec"] = greedy_sec
        rc_rep["run_dir"] = str(run_dir)
        per_seed_reports[seed_tag] = rc_rep
        ov = rc_rep["overall"]
        t100 = rc_rep["thresholds"]["valid_frac_eq_1.00"]
        print(
            f"[risk-cov] {seed_tag}: E2E={ov['answer_accuracy']*100:.2f}% | ValidStep={ov['valid_step_rate']*100:.2f}% | "
            f"Sel@1.00={t100['selective_accuracy']*100:.2f}% (Cov={t100['coverage']*100:.2f}%) | {greedy_sec:.1f}s",
            flush=True,
        )

        # Part 2 runs on the first checkpoint (s0) while loaded in VRAM
        if idx_s == 0:
            for temp in args.latent_temps:
                print(
                    f"[high-temp-bon] Evaluating {run_dir} at latent_temp={temp}, answer_temp={args.answer_temperature}, N={n_sorted}...",
                    flush=True,
                )
                per_ex_stoch: List[List[Dict[str, object]]] = [[] for _ in range(len(test_exs))]
                tot_sec = 0.0
                for k in range(n_max):
                    r_k, sec_k = run_rollout_pass_extended(
                        model,
                        test_exs,
                        batch_size=args.batch_size,
                        max_n_latent_forward=max_lat_fwd,
                        max_new_tokens=args.max_new_tokens,
                        latent_temperature=float(temp),
                        do_sample_answer=True,
                        answer_temperature=args.answer_temperature,
                        seed=args.eval_seed + k,
                    )
                    tot_sec += sec_k
                    for i_ex, r in enumerate(r_k):
                        per_ex_stoch[i_ex].append(r)

                bon_m = aggregate_bon_metrics(
                    greedy_rollouts,
                    per_ex_stoch,
                    n_values=n_sorted,
                    has_gold_steps=True,
                )
                div_m = summarize_rollout_diversity(per_ex_stoch)
                part2_by_temp[f"{temp:.1f}"] = {
                    "latent_temperature": float(temp),
                    "wall_clock_sec": tot_sec,
                    "metrics": bon_m,
                    "diversity": div_m,
                }
                print(
                    f"[high-temp-bon] T={temp}: Pass@1={bon_m['by_n']['1']['pass_at_n']*100:.2f}% | "
                    f"Pass@8={bon_m['by_n']['8']['pass_at_n']*100:.2f}% | "
                    f"UnwMaj@8={bon_m['by_n']['8']['unweighted_maj']['answer_accuracy']*100:.2f}% | "
                    f"VerMaj@8={bon_m['by_n']['8']['verifier_filtered_maj']['answer_accuracy']*100:.2f}% | "
                    f"UniqAns@8={div_m['mean_unique_answers']:.3f}",
                    flush=True,
                )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    three_seed_summary = aggregate_three_seed_risk_coverage(list(per_seed_reports.values()))

    report = {
        "dataset": "gsm8k_aug_test",
        "n_examples": len(test_exs),
        "device": str(device),
        "dtype": str(dtype),
        "model_name": args.model_name,
        "logged_baselines": {
            "cot_sft_acc": LOGGED_COT_SFT_ACC,
            "cot_sft_bs1_ms": LOGGED_COT_SFT_LAT_MS,
            "cot_sft_kv_kb": LOGGED_COT_SFT_KV_KB,
            "route_b_acc": LOGGED_ROUTE_B_ACC,
            "route_b_bs1_ms": LOGGED_ROUTE_B_LAT_MS,
            "route_b_kv_kb": LOGGED_ROUTE_B_KV_KB,
        },
        "part1_risk_coverage": {
            "per_seed": per_seed_reports,
            "three_seed_summary": three_seed_summary,
        },
        "part2_high_temp_bon": {
            "run_dir": str(args.run_dirs[0]),
            "n_values": n_sorted,
            "do_sample_answer": True,
            "answer_temperature": float(args.answer_temperature),
            "eval_seed": int(args.eval_seed),
            "by_latent_temp": part2_by_temp,
        },
    }
    _atomic_write_text(Path(args.out_json), json.dumps(report, indent=2))
    txt = format_report(report)
    _atomic_write_text(Path(args.out_txt), txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
