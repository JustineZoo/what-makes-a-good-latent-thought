#!/usr/bin/env python3
"""Standalone read-only Appendix F.3 RQ3 eval on GSM8K-Aug 3-seed (s0, s1, s2) disagreements.

Loads the 298 exact 2-way (A, B) disagreement prompts from
`outputs/cot_verified_flagged_split.json` (`per_example.route_b.{s0, s1, s2}`),
and scores (A, B) via teacher-forced sequence log-probabilities across t = 0..#L
on `m3_route_b_10ep_s0` and `m3_gsm8k_codi_faithful_k6_10ep_v2_s0` (full A100 BF16, zero rollout
sampling, zero edits to dlm/, causal_latent_eval.py, or results_log.md).

Writes exclusively to `outputs/causal_audit/gsm8k_rq3_3seed.{json,txt}`.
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.eval.gsm8k_metrics import nums_equal, parse_number

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
DEFAULT_SPLIT_JSON = "outputs/cot_verified_flagged_split.json"
DEFAULT_OUT_JSON = "outputs/causal_audit/gsm8k_rq3_3seed.json"
DEFAULT_OUT_TXT = "outputs/causal_audit/gsm8k_rq3_3seed.txt"
ROUTE_B_DIR = "outputs/m3_route_b_10ep_s0"
CODI_DIR = "outputs/m3_gsm8k_codi_faithful_k6_10ep_v2_s0"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def query_gpu_info() -> Dict[str, Any]:
    gpu_name = "none"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if lines:
            gpu_name = lines[0]
    except Exception:
        pass
    cap = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [0, 0]
    return {"hostname": socket.gethostname(), "gpu_name": gpu_name, "cuda_capability": cap}


def softmax_pair_fp64(a: float, b: float) -> Tuple[float, float]:
    m = max(a, b)
    ea = math.exp(a - m)
    eb = math.exp(b - m)
    denom = ea + eb
    return (ea / denom, eb / denom) if denom > 0.0 else (0.5, 0.5)


def extract_two_way_disagreements(split_json_path: Path) -> List[Dict[str, Any]]:
    """Extract exact 2-way distinct non-empty (A, B) answers across Route B s0, s1, s2."""
    payload = json.loads(split_json_path.read_text())
    rb = payload["per_example"]["route_b"]
    n = len(rb["s0"])
    items: List[Dict[str, Any]] = []
    for i in range(n):
        preds = {s: str(rb[s][i]["pred"]).strip() for s in ("s0", "s1", "s2")}
        nonempty = [v for v in preds.values() if v != ""]
        uniq = sorted(set(nonempty))
        if len(uniq) != 2:
            continue
        cand_a, cand_b = uniq[0], uniq[1]
        gold = str(rb["s0"][i]["gold"]).strip()
        gold_val = parse_number(gold)
        a_val = parse_number(cand_a)
        b_val = parse_number(cand_b)

        def _eq(x_s: str, x_v: Optional[float]) -> bool:
            if gold_val is not None and x_v is not None:
                return nums_equal(x_v, gold_val)
            return x_s == gold

        a_is_gold = _eq(cand_a, a_val)
        b_is_gold = _eq(cand_b, b_val)
        has_gold = bool(a_is_gold or b_is_gold)
        gold_choice = "A" if a_is_gold else ("B" if b_is_gold else None)

        s0_p = preds["s0"]
        if s0_p == cand_a:
            s0_choice = "A"
        elif s0_p == cand_b:
            s0_choice = "B"
        else:
            s0_choice = "empty"
        s0_count = sum(1 for v in nonempty if v == s0_p) if s0_p != "" else 0
        # For 3 nonempty predictions spanning 2 unique values, one appears twice (majority) and one once.
        # If one seed was empty (2 nonempty spanning 2 values), neither is a strict 2/3 majority.
        s0_is_majority = bool(s0_count >= 2)
        s0_is_gold = bool(s0_choice == gold_choice) if gold_choice is not None else False

        items.append({
            "idx": i,
            "question": str(rb["s0"][i]["question"]),
            "gold": gold,
            "cand_A": cand_a,
            "cand_B": cand_b,
            "preds_by_seed": preds,
            "n_nonempty": len(nonempty),
            "has_gold": has_gold,
            "gold_choice": gold_choice,
            "s0_choice": s0_choice,
            "s0_is_majority": s0_is_majority,
            "s0_is_gold": s0_is_gold,
        })
    return items


@torch.no_grad()
def _score_tf_sequence_logp(
    llm: torch.nn.Module,
    emb_layer: torch.nn.Module,
    prefix_embeds: torch.Tensor,
    tail_embeds: torch.Tensor,
    tgt_ids: List[int],
    device: torch.device,
) -> Tuple[float, float, int]:
    """Return `(sum_logp, mean_logp, n_tokens)` for `tgt_ids` using stateless `use_cache=False` forward."""
    assert len(tgt_ids) >= 1
    if len(tgt_ids) > 1:
        ans_in = torch.tensor(tgt_ids[:-1], device=device, dtype=torch.long).unsqueeze(0)
        ans_in_emb = emb_layer(ans_in).to(prefix_embeds.dtype)
        full_emb = torch.cat([prefix_embeds, tail_embeds, ans_in_emb], dim=1)
    else:
        full_emb = torch.cat([prefix_embeds, tail_embeds], dim=1)
    L = full_emb.shape[1]
    attn = torch.ones((1, L), device=device, dtype=torch.long)
    pos = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
    out = llm(inputs_embeds=full_emb, attention_mask=attn, position_ids=pos, use_cache=False)
    start = prefix_embeds.shape[1] + tail_embeds.shape[1] - 1
    logits = out.logits[0, start : start + len(tgt_ids), :].float()
    logp = F.log_softmax(logits, dim=-1)
    tgt_t = torch.tensor(tgt_ids, device=device, dtype=torch.long)
    tok_lp = logp[torch.arange(len(tgt_ids), device=device), tgt_t]
    return float(tok_lp.sum().item()), float(tok_lp.mean().item()), len(tgt_ids)


def _split_route_b_tail_and_target(tok, ans_str: str) -> Tuple[List[int], List[int]]:
    """Exact Route B training template `###Answer:{ans}<|eot_id|>` (BPE-safe colon merge check)."""
    eos_id = int(tok.eos_token_id)
    joined = list(tok.encode(f"Answer:{ans_str}", add_special_tokens=False))
    pref_only = list(tok.encode("Answer:", add_special_tokens=False))
    common = 0
    while common < len(pref_only) and common < len(joined) and pref_only[common] == joined[common]:
        common += 1
    tail = joined[:common] if common > 0 else pref_only[:1]
    target = joined[common:] + [eos_id]
    return tail, target


def _safe_mass(sum_lp_a: float, sum_lp_b: float) -> float:
    """Exact unnormalized probability mass p_A + p_B = exp(logp_A) + exp(logp_B) in float64."""
    pa = math.exp(max(-745.0, min(0.0, sum_lp_a)))
    pb = math.exp(max(-745.0, min(0.0, sum_lp_b)))
    return float(pa + pb)


@torch.no_grad()
def evaluate_route_b_3seed(
    items: Sequence[Dict[str, Any]],
    test_exs: Sequence[Any],
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    max_t_cap: int = 12,
) -> List[Dict[str, Any]]:
    from scripts.eval_verifier_risk_coverage import load_route_b_model

    model, cfg = load_route_b_model(Path(ROUTE_B_DIR), model_name, device=device, dtype=dtype)
    tok = model.tokenizer
    emb_layer = model.llm.get_input_embeddings()
    sep_id = int(model.thinking_separator_id)
    sep_emb = emb_layer(torch.tensor([[sep_id]], device=device, dtype=torch.long)).detach()
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))

    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for pos_i, it in enumerate(items):
        idx = int(it["idx"])
        ex = test_exs[idx]
        assert ex.question.strip() == it["question"].strip(), f"Question mismatch at idx={idx}"

        suffix = model.speed_template.format(model.R) + model.thinking_separator
        q_text = model.question_template.format(ex.question.strip()) + suffix
        q_ids = tok(q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        q_emb = emb_layer(q_ids)
        L_q = q_emb.shape[1]

        # Deterministic latent rollout up to natural '###' stop (capturing prefixes for t = 0..#L).
        model.llm.config.use_cache = True
        pref_by_t: Dict[int, torch.Tensor] = {0: q_emb.detach()}
        all_embeds = [q_emb]
        cur_mask = torch.ones((1, L_q), device=device, dtype=torch.long)
        cur_pos = torch.arange(L_q, device=device, dtype=torch.long).unsqueeze(0)
        out = model.llm(inputs_embeds=q_emb, attention_mask=cur_mask, position_ids=cur_pos, use_cache=True, output_hidden_states=True)
        past_kv = out.past_key_values
        pos_last = cur_pos[:, -1:]
        n_lat = 0
        for step_idx in range(1, max_lat_fwd + 1):
            h_last = out.hidden_states[-1][:, -1:, :].float()
            z_next = model.latent_policy(h_last, temperature=1e-6).mean
            if model.residual_colar:
                lat_emb = (z_next * model.embeds_std).to(dtype)
            else:
                lat_emb = model.codec_in_proj(z_next.to(model.codec_in_proj.weight.dtype)).to(dtype)
            all_embeds.append(lat_emb)
            cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=device, dtype=torch.long)], dim=1)
            pos_last = pos_last + 1
            n_lat += 1
            out = model.llm(inputs_embeds=lat_emb, attention_mask=cur_mask, position_ids=pos_last, past_key_values=past_kv, use_cache=True, output_hidden_states=True)
            past_kv = out.past_key_values
            if step_idx <= max_t_cap:
                pref_by_t[step_idx] = torch.cat(all_embeds, dim=1).detach()
            if int(out.logits[0, -1].argmax().item()) == sep_id:
                break
        if n_lat not in pref_by_t:
            pref_by_t[n_lat] = torch.cat(all_embeds, dim=1).detach()

        tail_a_ids, tgt_a = _split_route_b_tail_and_target(tok, it["cand_A"])
        tail_b_ids, tgt_b = _split_route_b_tail_and_target(tok, it["cand_B"])
        tail_a_emb = torch.cat([sep_emb, emb_layer(torch.tensor(tail_a_ids, device=device, dtype=torch.long)).unsqueeze(0)], dim=1)
        tail_b_emb = torch.cat([sep_emb, emb_layer(torch.tensor(tail_b_ids, device=device, dtype=torch.long)).unsqueeze(0)], dim=1)

        steps_data: List[Dict[str, Any]] = []
        for t in sorted(pref_by_t.keys()):
            sa, ma, la = _score_tf_sequence_logp(model.llm, emb_layer, pref_by_t[t], tail_a_emb, tgt_a, device)
            sb, mb, lb = _score_tf_sequence_logp(model.llm, emb_layer, pref_by_t[t], tail_b_emb, tgt_b, device)
            pa_s, pb_s = softmax_pair_fp64(sa, sb)
            pa_m, pb_m = softmax_pair_fp64(ma, mb)
            steps_data.append({
                "t": int(t),
                "is_terminal": (t == n_lat),
                "sum_logp_A": sa,
                "sum_logp_B": sb,
                "mean_logp_A": ma,
                "mean_logp_B": mb,
                "len_A": la,
                "len_B": lb,
                "p_A_sum": pa_s,
                "p_B_sum": pb_s,
                "p_A_mean": pa_m,
                "p_B_mean": pb_m,
                "ss_sum": float(min(pa_s, pb_s)),
                "ss_mean": float(min(pa_m, pb_m)),
                "unnorm_mass": _safe_mass(sa, sb),
            })

        records.append({
            **{k: it[k] for k in ("idx", "gold", "cand_A", "cand_B", "preds_by_seed", "n_nonempty", "has_gold", "gold_choice", "s0_choice", "s0_is_majority", "s0_is_gold")},
            "n_latent_pred": int(n_lat),
            "steps": steps_data,
        })
        if (pos_i + 1) % 50 == 0 or (pos_i + 1) == len(items):
            print(f"[gsm8k_rq3_3seed:route_b] {pos_i+1}/{len(items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records


def codi_tail_embeds_and_target_ids(
    model: Any,
    emb_layer: torch.nn.Module,
    answer_str: str,
    dtype: torch.dtype,
    device: torch.device,
    *,
    for_generation: bool = False,
) -> Tuple[torch.Tensor, List[int]]:
    """Build CODI answer-prefix tail embeddings and target IDs for both legacy and faithful recipes.

    - For free-running generation (`for_generation=True`), returns `[eot]` only when
      `model.generate_from_eot=True` (faithful CODI emits `'The answer is:'` itself).
    - For teacher-forced candidate scoring (`for_generation=False`), always appends `model.prefix_ids`
      to `tail_emb` so candidate log-prob excludes the shared prefix, and encodes `answer_str` with
      a leading space whenever `model.leading_space_answer=True`.
    """
    eot = model.eot_embed.to(device=device, dtype=dtype)
    if for_generation and bool(getattr(model, "generate_from_eot", False)):
        tail_emb = eot
    else:
        pref_t = torch.tensor(model.prefix_ids, device=device, dtype=torch.long).unsqueeze(0)
        tail_emb = torch.cat([eot, emb_layer(pref_t).to(dtype)], dim=1)

    eos_id = int(model.tokenizer.eos_token_id)
    if hasattr(model, "_encode_answer_with_distill_offset"):
        a_core, _ = model._encode_answer_with_distill_offset(answer_str)
        tgt_ids = list(a_core) + [eos_id]
    else:
        ans_clean = str(answer_str).strip()
        ans_text = f" {ans_clean}" if bool(getattr(model, "leading_space_answer", False)) else ans_clean
        tgt_ids = list(model.tokenizer.encode(ans_text, add_special_tokens=False)) + [eos_id]
    return tail_emb, tgt_ids


@torch.no_grad()
def evaluate_codi_3seed(
    items: Sequence[Dict[str, Any]],
    test_exs: Sequence[Any],
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Dict[str, Any]]:
    from dlm.train.train_codi import build_codi_model, faithful_codi_kwargs

    ck = torch.load(Path(CODI_DIR) / "codi_final.pt", map_location="cpu", weights_only=False)
    cfg = dict(ck.get("cfg", {}))
    model = build_codi_model(
        model_name=model_name,
        base_dtype=dtype,
        device=device,
        gradient_checkpointing=False,
        **faithful_codi_kwargs(cfg),
    )
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    tok = model.tokenizer
    emb_layer = model.get_input_embeddings()
    eos_id = int(tok.eos_token_id)
    # Teacher-forced candidate scoring always places model.prefix_ids in tail_emb so shared prefix
    # does not dilute candidate mean_logp; faithful target IDs preserve the leading space.
    tail_emb, _ = codi_tail_embeds_and_target_ids(model, emb_layer, "0", dtype, device, for_generation=False)
    n_lat = int(model.n_latents)

    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for pos_i, it in enumerate(items):
        idx = int(it["idx"])
        ex = test_exs[idx]
        q_ids = (
            model._encode_question(ex.question)
            if hasattr(model, "_encode_question")
            else list(tok.encode(model.question_template.format(ex.question.strip()), add_special_tokens=bool(getattr(model, "use_bos", False))))
        )
        q_emb = emb_layer(torch.tensor(q_ids, device=device, dtype=torch.long).unsqueeze(0))
        prefix = torch.cat([q_emb, model.bot_embed.to(dtype)], dim=1)
        L_p = prefix.shape[1]

        model.llm.config.use_cache = True
        pref_by_t: Dict[int, torch.Tensor] = {0: prefix.detach()}
        all_embeds = [prefix]
        cur_mask = torch.ones((1, L_p), device=device, dtype=torch.long)
        cur_pos = torch.arange(L_p, device=device, dtype=torch.long).unsqueeze(0)
        out = model.llm(inputs_embeds=prefix, attention_mask=cur_mask, position_ids=cur_pos, use_cache=True, output_hidden_states=True)
        past_kv = out.past_key_values
        pos_last = cur_pos[:, -1:]
        z = model.prj(out.hidden_states[-1][:, -1:, :].float()).to(dtype)
        for step_idx in range(1, n_lat + 1):
            all_embeds.append(z)
            cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=device, dtype=torch.long)], dim=1)
            pos_last = pos_last + 1
            out = model.llm(inputs_embeds=z, attention_mask=cur_mask, position_ids=pos_last, past_key_values=past_kv, use_cache=True, output_hidden_states=True)
            past_kv = out.past_key_values
            pref_by_t[step_idx] = torch.cat(all_embeds, dim=1).detach()
            if step_idx < n_lat:
                z = model.prj(out.hidden_states[-1][:, -1:, :].float()).to(dtype)

        _, tgt_a = codi_tail_embeds_and_target_ids(model, emb_layer, it["cand_A"], dtype, device, for_generation=False)
        _, tgt_b = codi_tail_embeds_and_target_ids(model, emb_layer, it["cand_B"], dtype, device, for_generation=False)

        steps_data: List[Dict[str, Any]] = []
        for t in range(0, n_lat + 1):
            sa, ma, la = _score_tf_sequence_logp(model.llm, emb_layer, pref_by_t[t], tail_emb, tgt_a, device)
            sb, mb, lb = _score_tf_sequence_logp(model.llm, emb_layer, pref_by_t[t], tail_emb, tgt_b, device)
            pa_s, pb_s = softmax_pair_fp64(sa, sb)
            pa_m, pb_m = softmax_pair_fp64(ma, mb)
            steps_data.append({
                "t": int(t),
                "is_terminal": (t == n_lat),
                "sum_logp_A": sa,
                "sum_logp_B": sb,
                "mean_logp_A": ma,
                "mean_logp_B": mb,
                "len_A": la,
                "len_B": lb,
                "p_A_sum": pa_s,
                "p_B_sum": pb_s,
                "p_A_mean": pa_m,
                "p_B_mean": pb_m,
                "ss_sum": float(min(pa_s, pb_s)),
                "ss_mean": float(min(pa_m, pb_m)),
                "unnorm_mass": _safe_mass(sa, sb),
            })

        records.append({
            **{k: it[k] for k in ("idx", "gold", "cand_A", "cand_B", "preds_by_seed", "n_nonempty", "has_gold", "gold_choice", "s0_choice", "s0_is_majority", "s0_is_gold")},
            "n_latent_pred": n_lat,
            "steps": steps_data,
        })
        if (pos_i + 1) % 50 == 0 or (pos_i + 1) == len(items):
            print(f"[gsm8k_rq3_3seed:codi] {pos_i+1}/{len(items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records


def _agg_stats(vals: Sequence[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "std": None, "sem": None}
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "sem": None}
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {"n": int(arr.size), "mean": float(arr.mean()), "std": std, "sem": std / math.sqrt(arr.size)}


def _summarize_subset(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize by normalized progress bin t/#L, exact t=0, terminal step #L, and exact #L==6."""
    norm_bins = [
        ("t=0", lambda t, L: t == 0),
        ("(0,0.25]", lambda t, L: L > 0 and 0.0 < (t / L) <= 0.25),
        ("(0.25,0.50]", lambda t, L: L > 0 and 0.25 < (t / L) <= 0.50),
        ("(0.50,0.75]", lambda t, L: L > 0 and 0.50 < (t / L) <= 0.75),
        ("(0.75,1.00)", lambda t, L: L > 0 and 0.75 < (t / L) < 1.0 - 1e-12),
        ("terminal_L", lambda t, L: L > 0 and t == L),
    ]
    by_norm: Dict[str, Any] = {}
    for bname, fn in norm_bins:
        ss_s, ss_m, mass, p_gold_s, p_gold_m, p_s0_s, p_maj_s = [], [], [], [], [], [], []
        for r in records:
            L = int(r["n_latent_pred"])
            g_ch = r["gold_choice"]
            s0_ch = r["s0_choice"]
            s0_maj = bool(r["s0_is_majority"])
            for st in r["steps"]:
                t = int(st["t"])
                if not fn(t, L):
                    continue
                ss_s.append(float(st["ss_sum"]))
                ss_m.append(float(st["ss_mean"]))
                mass.append(float(st["unnorm_mass"]))
                if g_ch in ("A", "B"):
                    p_gold_s.append(float(st[f"p_{g_ch}_sum"]))
                    p_gold_m.append(float(st[f"p_{g_ch}_mean"]))
                if s0_ch in ("A", "B"):
                    p_s0_s.append(float(st[f"p_{s0_ch}_sum"]))
                    maj_ch = s0_ch if s0_maj else ("B" if s0_ch == "A" else "A")
                    if int(r["n_nonempty"]) == 3:
                        p_maj_s.append(float(st[f"p_{maj_ch}_sum"]))
        by_norm[bname] = {
            "ss_sum": _agg_stats(ss_s),
            "ss_mean": _agg_stats(ss_m),
            "unnorm_mass": _agg_stats(mass),
            "p_gold_sum": _agg_stats(p_gold_s),
            "p_gold_mean": _agg_stats(p_gold_m),
            "p_s0_sum": _agg_stats(p_s0_s),
            "p_majority_sum": _agg_stats(p_maj_s),
        }

    # Exact #L_pred == 6 slice (steps t = 0..6)
    rec6 = [r for r in records if int(r["n_latent_pred"]) == 6]
    by_L6: Dict[str, Any] = {}
    if rec6:
        for t in range(0, 7):
            ss_s, ss_m, mass, p_gold_s, p_maj_s = [], [], [], [], []
            for r in rec6:
                st = next((x for x in r["steps"] if int(x["t"]) == t), None)
                if st is None:
                    continue
                ss_s.append(float(st["ss_sum"]))
                ss_m.append(float(st["ss_mean"]))
                mass.append(float(st["unnorm_mass"]))
                if r["gold_choice"] in ("A", "B"):
                    p_gold_s.append(float(st[f"p_{r['gold_choice']}_sum"]))
                if r["s0_choice"] in ("A", "B") and int(r["n_nonempty"]) == 3:
                    maj_ch = r["s0_choice"] if r["s0_is_majority"] else ("B" if r["s0_choice"] == "A" else "A")
                    p_maj_s.append(float(st[f"p_{maj_ch}_sum"]))
            by_L6[str(t)] = {
                "ss_sum": _agg_stats(ss_s),
                "ss_mean": _agg_stats(ss_m),
                "unnorm_mass": _agg_stats(mass),
                "p_gold_sum": _agg_stats(p_gold_s),
                "p_majority_sum": _agg_stats(p_maj_s),
            }

    return {"n_examples": len(records), "n_L6": len(rec6), "by_norm_progress": by_norm, "exact_L6": by_L6}


def summarize_model_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    subsets = {
        "overall": list(records),
        "gold_vs_wrong": [r for r in records if bool(r["has_gold"])],
        "wrong_vs_wrong": [r for r in records if not bool(r["has_gold"])],
        "s0_eq_gold": [r for r in records if bool(r["has_gold"]) and bool(r["s0_is_gold"])],
        "s0_eq_wrong_in_gvw": [r for r in records if bool(r["has_gold"]) and not bool(r["s0_is_gold"])],
        "s0_is_majority": [r for r in records if bool(r["s0_is_majority"])],
        "s0_is_minority": [r for r in records if (not bool(r["s0_is_majority"])) and int(r["n_nonempty"]) == 3],
    }
    return {name: _summarize_subset(sub) for name, sub in subsets.items()}


def format_txt_report(report: Mapping[str, Any]) -> str:
    lines = [
        "==========================================================================================",
        " GSM8K-Aug 3-Seed Disagreement RQ3 Superposition (Appendix F.3, s0 TF-only)",
        "==========================================================================================",
        f"Host: {report['meta']['hostname']} | GPU: {report['meta']['gpu_name']} | Dtype: {report['meta']['dtype']}",
        f"Disagreement prompts: n={report['n_prompts']} (gold_vs_wrong={report['n_gold_vs_wrong']}, wrong_vs_wrong={report['n_wrong_vs_wrong']})",
        "",
    ]
    for mk, mblk in report["summaries"].items():
        lines.append(f"--- Model: {mk} ---")
        for sub_name in ("overall", "gold_vs_wrong", "wrong_vs_wrong", "s0_eq_gold", "s0_eq_wrong_in_gvw"):
            sb = mblk[sub_name]
            lines.append(f"  [{sub_name}] n={sb['n_examples']} (n_L6={sb['n_L6']})")
            lines.append(f"    {'Bin':<12s} | {'n':>4s} | {'SS_sum':>7s} | {'SS_mean':>7s} | {'Mass(A+B)':>9s} | {'P(gold)_s':>9s} | {'P(s0)_s':>8s}")
            for bn, bdata in sb["by_norm_progress"].items():
                def _f(k):
                    m = bdata[k]["mean"]
                    return f"{m:7.4f}" if m is not None else "   N/A "
                lines.append(
                    f"    {bn:<12s} | {bdata['ss_sum']['n']:4d} | {_f('ss_sum')} | {_f('ss_mean')} | "
                    f"{_f('unnorm_mass'):>9s} | {_f('p_gold_sum'):>9s} | {_f('p_s0_sum'):>8s}"
                )
        lines.append("")
    lines.append("==========================================================================================")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="GSM8K-Aug 3-seed disagreement RQ3 (TF-only)")
    p.add_argument("--split-json", default=DEFAULT_SPLIT_JSON)
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    p.add_argument("--out-txt", default=DEFAULT_OUT_TXT)
    p.add_argument("--skip-codi", action="store_true")
    p.add_argument("--require-bf16", action="store_true")
    p.add_argument("--max-n", type=int, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    use_bf16 = device.type == "cuda" and cap[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    gpu_info = query_gpu_info()
    if args.require_bf16 and not use_bf16:
        raise RuntimeError(f"BF16 required on A100/H100, got {gpu_info} dtype={dtype}")

    items = extract_two_way_disagreements(Path(args.split_json))
    if args.max_n is not None:
        items = items[: args.max_n]
    test_exs = list(load_gsm8k_aug_splits(mode="cot", seed=0)["test"])

    print(
        f"[gsm8k_rq3_3seed] host={gpu_info['hostname']} gpu={gpu_info['gpu_name']} dtype={dtype} "
        f"n_prompts={len(items)} gvw={sum(x['has_gold'] for x in items)} wvw={sum(not x['has_gold'] for x in items)}",
        flush=True,
    )

    per_example: Dict[str, List[Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}

    rb_recs = evaluate_route_b_3seed(items, test_exs, args.model_name, device, dtype)
    per_example["gsm8k_route_b"] = rb_recs
    summaries["gsm8k_route_b"] = summarize_model_records(rb_recs)

    if not args.skip_codi:
        codi_recs = evaluate_codi_3seed(items, test_exs, args.model_name, device, dtype)
        per_example["gsm8k_codi"] = codi_recs
        summaries["gsm8k_codi"] = summarize_model_records(codi_recs)

    report = {
        "dataset": "gsm8k_aug_test_3seed_disagreement",
        "source_split_json": args.split_json,
        "meta": {**gpu_info, "dtype": str(dtype), "model_name": args.model_name, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "n_prompts": len(items),
        "n_gold_vs_wrong": sum(1 for x in items if x["has_gold"]),
        "n_wrong_vs_wrong": sum(1 for x in items if not x["has_gold"]),
        "summaries": summaries,
        "per_example": per_example,
    }
    atomic_write_text(Path(args.out_json), json.dumps(report, indent=2))
    txt = format_txt_report(report)
    atomic_write_text(Path(args.out_txt), txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
