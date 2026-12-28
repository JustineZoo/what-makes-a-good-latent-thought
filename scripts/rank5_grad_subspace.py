#!/usr/bin/env python3
"""Rank 5: Aswal et al. (2026, arXiv:2606.12689v2) gradient-subspace B_t analysis
+ Route B Idea-2 Delta z_j projection.

Implements verbatim:
  - G_t = [grad_{h_{i,t}} L_i] for both gold-label loss L_i(y*) and predicted-token loss L_i(y_hat)
    at the true communicated latent interface:
      * Route B: BOTH pre-codec_in_proj `z_next` (R^256, bias-free, exact Idea-2 Delta z_j space)
        AND post-codec_in_proj `lat_embed = W z_next + b` (R^2048, disclosing ||b||).
      * CoLaR+CA / CoLaR c=5: `lat_embed = sample_val * embeds_std` (R^2048, bias-free).
      * Faithful CODI (pluggable stub for after Rank 4): `z = prj(h_last)` (R^2048).
  - Top-k_t right singular vectors B_t in R^{D x k_t} capturing 95% cumulative squared-singular-value energy.
  - Intervention h_{i,t} <- h_{i,t} + (alpha - 1) B_t B_t^T h_{i,t} for
    alpha in {0, 0.5, 1, 1.5, 2, 5, 10, 25, 50, 100} vs QR-orthonormal Gaussian random B_t^{rand},
    evaluated with exact two-sided McNemar, BH-FDR q, and 1,000-resample paired bootstrap 95% CI.
  - Adjacent-step subspace stability s_t = mean sigma(B_t^T B_{t+1})^2, off-diagonal cos^2,
    ||h_c|| / ||h||, and gold-vs-pred subspace alignment (Table 10 of 2606.12689v2).
  - Route B Idea-2 semantic edit delta projection Delta z_j = z_cf - z_base from Job 1144341
    onto B_j vs 20-draw B_j^{rand} and isotropic k_j / D (in-sample and 2-fold out-of-sample),
    stratified by outcome_class (`faithful_e2e` vs `operand_copied_error` vs other).

Note on gradient scope (disclosed verbatim in output JSON):
  Gradients g_{i,t} = grad_{h_{i,t}} L_i are direct transformer-path gradients on the cached
  baseline trajectory [Q, h_1, ..., h_L, ###, target], holding other h_{i,s} fixed (non-unrolled
  through latent_policy). All outputs are written strictly under --out-dir.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
DEFAULT_OUT_DIR = "outputs/rank5_grad_subspace_20261227"
ALPHAS: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
ENERGY_THRESHOLD = 0.95

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "gsm8k_route_b": {
        "family": "route_b",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_route_b_10ep_s0",
        "ckpt_file": "colar_codec_gen_final.pt",
        "expected_acc": 0.4184988627748294,
        "alt_expected_acc": 0.41546626231993933,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "gsm8k_colar_ca": {
        "family": "colar",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_colar_ca_b12_4_10ep_s0",
        "ckpt_file": "colar_final.pt",
        "expected_acc": 0.4025777103866566,
        "alt_expected_acc": 0.400303260045489,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "gsm8k_colar_c5": {
        "family": "colar",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_colar7_10ep_s0",
        "ckpt_file": "colar_final.pt",
        "expected_acc": 0.34268385140257773,
        "alt_expected_acc": 0.3472327520849128,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "prosqa_route_b": {
        "family": "route_b",
        "dataset": "prosqa",
        "run_dir": "outputs/m3_prosqa_rb_gen_15ep_s0",
        "ckpt_file": "colar_codec_gen_final.pt",
        "expected_acc": 0.97,
        "alt_expected_acc": None,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "prosqa_colar_ca": {
        "family": "colar",
        "dataset": "prosqa",
        "run_dir": "outputs/m3_prosqa_colar_ca_b12_4_15ep_s0",
        "ckpt_file": "colar_final.pt",
        "expected_acc": 0.948,
        "alt_expected_acc": 0.952,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "prosqa_colar_c5": {
        "family": "colar",
        "dataset": "prosqa",
        "run_dir": "outputs/m3_prosqa_colar7_15ep_s0",
        "ckpt_file": "colar_final.pt",
        "expected_acc": 0.9427,
        "alt_expected_acc": None,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    # Pluggable faithful CODI entries for after Rank 4 completes.
    "gsm8k_codi_faithful": {
        "family": "codi",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_gsm8k_codi_faithful_k6_10ep_v2_s0",
        "ckpt_file": "codi_final.pt",
        "expected_acc": None,
        "alt_expected_acc": None,
        "max_new_tokens": 32,
        "max_k_cap": 6,
    },
    "prosqa_codi_faithful": {
        "family": "codi",
        "dataset": "prosqa",
        "run_dir": "outputs/m3_prosqa_codi_faithful_k6_15ep_s0",
        "ckpt_file": "codi_final.pt",
        "expected_acc": None,
        "alt_expected_acc": None,
        "max_new_tokens": 32,
        "max_k_cap": 6,
    },
}


# ---------------------------------------------------------------------------
# Pure NumPy mathematical primitives (unit-testable without torch/GPU)
# ---------------------------------------------------------------------------


def compute_gradient_subspace_np(
    G: np.ndarray,
    energy_threshold: float = ENERGY_THRESHOLD,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Compute B_t in R^{D x k_t} from top-k_t right singular vectors capturing `energy_threshold` energy.

    Energy uses squared singular values: cumsum(s^2) / sum(s^2) >= energy_threshold.
    Uncentered SVD of G = [g_1; ...; g_N] matching Aswal et al. (2606.12689v2) Section 5.
    """
    G64 = np.asarray(G, dtype=np.float64)
    if G64.ndim != 2 or G64.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D matrix G, got {G64.shape}")
    if not np.all(np.isfinite(G64)):
        raise ValueError("Non-finite values found in gradient matrix G")
    _, s, vt = np.linalg.svd(G64, full_matrices=False)
    s2 = s ** 2
    tot = float(s2.sum())
    if tot <= 0.0 or not math.isfinite(tot):
        raise ValueError(f"Zero/non-finite spectral energy in gradient matrix: {tot}")
    cum = np.cumsum(s2) / tot
    k = int(np.searchsorted(cum, energy_threshold, side="left")) + 1
    k = max(1, min(k, vt.shape[0]))
    B = vt[:k, :].T.copy()  # (D, k)
    return B, k, cum


def qr_random_basis_np(D: int, k: int, seed: int) -> np.ndarray:
    """Rank-matched orthonormal basis B_rand in R^{D x k} via QR on Gaussian noise."""
    rng = np.random.RandomState(int(seed))
    M = rng.randn(int(D), int(k))
    Q, _ = np.linalg.qr(M, mode="reduced")
    return Q[:, :k].copy()


def subspace_similarity_cos2_np(B1: np.ndarray, B2: np.ndarray) -> float:
    """Mean squared principal-angle cosine: mean(sigma(B1^T B2)^2)."""
    s = np.linalg.svd(B1.T @ B2, compute_uv=False)
    return float(np.mean(s ** 2))


def apply_subspace_intervention_np(h: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    """Apply h <- h + (alpha - 1) B B^T h along last dimension."""
    proj = (h @ B) @ B.T
    return h + (float(alpha) - 1.0) * proj


def project_deltas_onto_basis_np(
    deltas: np.ndarray,
    B: np.ndarray,
    n_rand_draws: int = 20,
    seed: int = 0,
) -> Dict[str, Any]:
    """Measure energy & amplitude concentration of delta vectors in span(B) vs rank-matched QR random bases."""
    D, k = B.shape
    X = np.asarray(deltas, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    norms2 = np.sum(X ** 2, axis=1)
    valid = norms2 > 1e-24
    if not np.any(valid):
        return {"n": 0}
    Xv = X[valid]
    nv2 = norms2[valid]
    nv = np.sqrt(nv2)

    proj_e2 = np.sum((Xv @ B) ** 2, axis=1)
    e_frac = proj_e2 / nv2
    a_frac = np.sqrt(np.clip(e_frac, 0.0, 1.0))

    rand_e_means: List[float] = []
    rand_e_per_vec = np.zeros_like(e_frac)
    for r_i in range(n_rand_draws):
        Br = qr_random_basis_np(D, k, seed=seed + 997 * r_i)
        re2 = np.sum((Xv @ Br) ** 2, axis=1) / nv2
        rand_e_means.append(float(re2.mean()))
        rand_e_per_vec += re2
    rand_e_per_vec /= max(1, n_rand_draws)

    iso_e = k / float(D)
    return {
        "n": int(Xv.shape[0]),
        "D": int(D),
        "k": int(k),
        "isotropic_expected_energy": float(iso_e),
        "energy_frac_mean": float(e_frac.mean()),
        "energy_frac_std_ddof1": float(e_frac.std(ddof=1)) if len(e_frac) >= 2 else 0.0,
        "energy_frac_median": float(np.median(e_frac)),
        "amp_frac_mean": float(a_frac.mean()),
        "rand_energy_frac_mean": float(np.mean(rand_e_means)),
        "rand_energy_frac_std_ddof1": float(np.std(rand_e_means, ddof=1)) if len(rand_e_means) >= 2 else 0.0,
        "ratio_vs_rand": float(e_frac.mean() / max(1e-12, float(np.mean(rand_e_means)))),
        "ratio_vs_isotropic": float(e_frac.mean() / max(1e-12, iso_e)),
        "per_vec_energy_grad": e_frac.tolist(),
        "per_vec_energy_rand": rand_e_per_vec.tolist(),
    }


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _compute_subspace_bundle(
    grads_by_t: Mapping[int, np.ndarray],
    hs_by_t: Mapping[int, np.ndarray],
    ts: Sequence[int],
    energy_threshold: float,
    seed_base: int,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[str, Any]]:
    bases: Dict[int, np.ndarray] = {}
    rands: Dict[int, np.ndarray] = {}
    ranks: Dict[str, int] = {}
    norm_fracs: Dict[str, float] = {}
    energy_fracs: Dict[str, float] = {}
    n_by_t: Dict[str, int] = {}

    for t in ts:
        G = grads_by_t[t]
        H = hs_by_t[t]
        B, k, _ = compute_gradient_subspace_np(G, energy_threshold=energy_threshold)
        D = B.shape[0]
        # Verify orthonormality
        orth_err = float(np.max(np.abs(B.T @ B - np.eye(k))))
        assert orth_err < 1e-4, f"Orthonormality fail at t={t}: {orth_err}"
        Br = qr_random_basis_np(D, k, seed=seed_base + 101 * t)
        bases[t] = B
        rands[t] = Br
        ranks[str(t)] = int(k)
        n_by_t[str(t)] = int(G.shape[0])

        hn = np.linalg.norm(H, axis=1)
        valid = hn > 1e-12
        proj_n = np.linalg.norm(H[valid] @ B, axis=1)
        norm_fracs[str(t)] = float(np.mean(proj_n / hn[valid]))
        energy_fracs[str(t)] = float(np.mean((proj_n / hn[valid]) ** 2))

    adj_st: Dict[str, float] = {}
    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        adj_st[f"{t0}-{t1}"] = subspace_similarity_cos2_np(bases[t0], bases[t1])
    off_vals: List[float] = []
    for i in range(len(ts)):
        for j in range(i + 1, len(ts)):
            if abs(ts[i] - ts[j]) > 1:
                off_vals.append(subspace_similarity_cos2_np(bases[ts[i]], bases[ts[j]]))

    diag = {
        "n_by_t": n_by_t,
        "D": int(next(iter(bases.values())).shape[0]),
        "energy_threshold": float(energy_threshold),
        "k_by_t": ranks,
        "k_mean": float(np.mean(list(ranks.values()))),
        "norm_frac_hc_over_h_by_t": norm_fracs,
        "norm_frac_mean": float(np.mean(list(norm_fracs.values()))),
        "energy_frac_by_t": energy_fracs,
        "energy_frac_mean": float(np.mean(list(energy_fracs.values()))),
        "adj_stability_s_t": adj_st,
        "adj_stability_mean": float(np.mean(list(adj_st.values()))) if adj_st else None,
        "off_diag_cos2_mean": float(np.mean(off_vals)) if off_vals else None,
        "off_diag_cos2_std_ddof1": float(np.std(off_vals, ddof=1)) if len(off_vals) >= 2 else 0.0,
    }
    return bases, rands, diag


# ---------------------------------------------------------------------------
# GPU Model Rollout, Direct Gradient Extraction, Batched Alpha Sweep & Idea-2
# ---------------------------------------------------------------------------


def _build_gold_target_ids(adapter, gold_answer: str, sep_id: int) -> List[int]:
    if adapter.family == "codi":
        return adapter._encode_codi_target_ids(gold_answer)
    eos_str = adapter.tok.eos_token or ""
    a_text = f"{adapter.model.thinking_separator}{adapter.model.answer_template.format(str(gold_answer).strip())}{eos_str}"
    ids = adapter.tok(a_text, add_special_tokens=False)["input_ids"]
    if ids and int(ids[0]) == int(sep_id):
        return [int(x) for x in ids[1:]]
    # Fallback: encode answer_template alone
    ids2 = adapter.tok(f"{adapter.model.answer_template.format(str(gold_answer).strip())}{eos_str}", add_special_tokens=False)["input_ids"]
    return [int(x) for x in ids2]


def _extract_example_cache_and_grads(
    adapter,
    examples: Sequence[Any],
    loss_types: Sequence[str],
    max_t: int = 6,
) -> Dict[str, Any]:
    """Run baseline bs=1 rollout (verified against adapter.get_baseline) + direct grad extraction."""
    import torch
    import torch.nn.functional as F
    from scripts.causal_latent_eval import canonical_pred_str, check_correct

    device = adapter.device
    dtype = adapter.dtype
    emb_layer = adapter.emb_layer
    is_route_b = adapter.family == "route_b"
    is_codi = adapter.family == "codi"
    sep_emb = adapter._tf_tail_embeds() if is_codi else adapter.sep_emb
    sep_id = None if is_codi else int(adapter.sep_id)
    eos_id = int(adapter.tok.eos_token_id)

    W_proj = None
    b_proj_norm = None
    if is_route_b and not adapter.model.residual_colar:
        W_proj = adapter.model.codec_in_proj.weight.detach().float().cpu().numpy()  # (2048, 256)
        b_proj = adapter.model.codec_in_proj.bias.detach().float().cpu().numpy()
        b_proj_norm = float(np.linalg.norm(b_proj))

    records: List[Dict[str, Any]] = []
    # grads[space][loss_type][t] = list of 1D numpy float32 arrays
    spaces = ["pre_proj", "post_proj"] if (is_route_b and W_proj is not None) else ["post_proj"]
    grads: Dict[str, Dict[str, Dict[int, List[np.ndarray]]]] = {
        sp: {lt: {t: [] for t in range(1, max_t + 1)} for lt in loss_types} for sp in spaces
    }
    vecs: Dict[str, Dict[int, List[np.ndarray]]] = {
        sp: {t: [] for t in range(1, max_t + 1)} for sp in spaces
    }
    rec_indices: Dict[int, List[int]] = {t: [] for t in range(1, max_t + 1)}
    l6_indices: List[int] = []
    n_correct = 0
    n_nonfinite_grads = 0

    t0 = time.perf_counter()
    for i, ex in enumerate(examples):
        ro, z_list = adapter._rollout_internal(
            ex.question,
            generate_answer=True,
            save_latents=True,
        )
        # Reconstruct exact question prefix embeds & generated pred_ids
        if is_codi:
            q_embeds = adapter._prefix_embeds(ex.question).detach()
            pred_gen_ids = adapter._encode_codi_target_ids(ro.pred_raw)
        else:
            q_embeds = adapter._question_embeds(ex.question).detach()
            # Tokenize exact greedy output + eos so pred loss targets model's own tokens
            raw_p_ids = adapter.tok(ro.pred_raw, add_special_tokens=False)["input_ids"]
            pred_gen_ids = [int(x) for x in raw_p_ids] + [eos_id]

        ext, _ = canonical_pred_str(ro.pred_raw, adapter.dataset)
        is_corr = bool(check_correct(ext, ex, adapter.dataset))
        if is_corr:
            n_correct += 1
        L = len(z_list)
        if L == 6:
            l6_indices.append(i)

        # Build latent tensors in fp32 for clean gradients
        z_stack = torch.stack([z.float().reshape(-1) for z in z_list], dim=0).to(device)  # (L, D_z)
        with torch.no_grad():
            if is_route_b and not adapter.model.residual_colar:
                h_post_det = adapter.model.codec_in_proj(z_stack.to(adapter.model.codec_in_proj.weight.dtype)).float()
            elif is_route_b:
                h_post_det = z_stack * float(adapter.model.embeds_std)
            elif is_codi:
                h_post_det = z_stack.clone()
            else:
                if adapter.model.use_c2:
                    h_post_det = adapter.model.latent_policy.combine_slots(z_stack.unsqueeze(0))[0].float() * float(adapter.embeds_std)
                else:
                    h_post_det = z_stack * float(adapter.embeds_std)

        # Store latent vectors for t=1..min(L, max_t)
        for t in range(1, min(L, max_t) + 1):
            rec_indices[t].append(i)
            vecs["post_proj"][t].append(h_post_det[t - 1].detach().cpu().numpy().astype(np.float32))
            if "pre_proj" in spaces:
                vecs["pre_proj"][t].append(z_stack[t - 1].detach().cpu().numpy().astype(np.float32))

        # Extract direct transformer-path gradients for each loss_type
        gold_ids = _build_gold_target_ids(adapter, ex.answer, sep_id=sep_id if sep_id is not None else -1)
        target_map = {"gold": gold_ids, "pred": pred_gen_ids}
        q_len = q_embeds.shape[1]
        s_len = sep_emb.shape[1]

        adapter.model.llm.zero_grad(set_to_none=True)
        for lt in loss_types:
            tgt_ids = target_map[lt]
            if not tgt_ids:
                tgt_ids = [eos_id]
            tgt_t = torch.tensor([tgt_ids], device=device, dtype=torch.long)
            # Input feeds [Q, h_1..h_L, sep, tgt[:-1]] and predicts tgt at positions [q_len+L+s_len-1 : ...]
            lat_leaf = h_post_det.clone().detach().unsqueeze(0).requires_grad_(True)
            parts = [q_embeds.to(dtype), lat_leaf.to(dtype), sep_emb.to(dtype)]
            if len(tgt_ids) > 1:
                parts.append(emb_layer(tgt_t[:, :-1]).detach().to(dtype))
            full_emb = torch.cat(parts, dim=1)
            mask = torch.ones((1, full_emb.shape[1]), device=device, dtype=torch.long)
            pos = torch.arange(full_emb.shape[1], device=device, dtype=torch.long).unsqueeze(0)

            out = adapter.model.llm(
                inputs_embeds=full_emb,
                attention_mask=mask,
                position_ids=pos,
                use_cache=False,
            )
            start_pos = q_len + L + s_len - 1
            logits_slice = out.logits[0, start_pos : start_pos + len(tgt_ids), :].float()
            loss = F.cross_entropy(logits_slice, tgt_t[0])
            loss.backward()

            g_post = lat_leaf.grad[0].detach().float().cpu().numpy()  # (L, 2048)
            if not np.all(np.isfinite(g_post)):
                n_nonfinite_grads += 1
                g_post = np.nan_to_num(g_post, nan=0.0, posinf=0.0, neginf=0.0)
            g_pre = (g_post @ W_proj) if ("pre_proj" in spaces and W_proj is not None) else None

            for t in range(1, min(L, max_t) + 1):
                grads["post_proj"][lt][t].append(g_post[t - 1].astype(np.float32))
                if g_pre is not None:
                    grads["pre_proj"][lt][t].append(g_pre[t - 1].astype(np.float32))

            adapter.model.llm.zero_grad(set_to_none=True)

        records.append(
            {
                "idx": i,
                "n_latent": L,
                "pred_raw": ro.pred_raw,
                "pred_ext": ext,
                "correct": is_corr,
                "gold_answer": str(ex.answer),
                "q_embeds_cpu": q_embeds[0].detach().cpu() if L == 6 else None,
                "z_stack_cpu": z_stack.detach().cpu() if L == 6 else None,
                "h_post_cpu": h_post_det.detach().cpu() if L == 6 else None,
            }
        )
        if (i + 1) % 200 == 0 or i + 1 == len(examples):
            print(
                f"[rank5:{adapter.model_key}] cached+grad {i+1}/{len(examples)} "
                f"| acc={n_correct/(i+1)*100:.2f}% | L6={len(l6_indices)} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return {
        "records": records,
        "spaces": spaces,
        "grads": grads,
        "vecs": vecs,
        "rec_indices": rec_indices,
        "l6_indices": l6_indices,
        "acc": n_correct / max(1, len(examples)),
        "n_total": len(examples),
        "n_correct": n_correct,
        "n_nonfinite_grads": n_nonfinite_grads,
        "b_proj_norm": b_proj_norm,
        "W_proj": W_proj,
        "sep_emb_cpu": sep_emb.detach().cpu(),
    }


def _batched_eval_intervened_l6(
    adapter,
    l6_records: Sequence[Mapping[str, Any]],
    examples: Sequence[Any],
    sep_emb_cpu,
    space: str,
    bases: Mapping[int, np.ndarray],
    alpha: float,
    batch_size: int = 16,
) -> Tuple[List[bool], List[str]]:
    """Evaluate simultaneous t=1..6 subspace intervention on L=6 records via left-padded batched generate."""
    import torch
    from scripts.causal_latent_eval import canonical_pred_str, check_correct

    device = adapter.device
    dtype = adapter.dtype
    sep_emb = sep_emb_cpu.to(device=device, dtype=dtype)
    is_route_b_pre = adapter.family == "route_b" and space == "pre_proj" and not adapter.model.residual_colar

    corr_out: List[bool] = []
    ext_out: List[str] = []
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": adapter.max_new_tokens,
        "do_sample": False,
        "pad_token_id": adapter.tok.pad_token_id,
        "eos_token_id": adapter.tok.eos_token_id,
    }

    with torch.no_grad():
        for start in range(0, len(l6_records), batch_size):
            chunk = l6_records[start : start + batch_size]
            seqs: List[torch.Tensor] = []
            for r in chunk:
                q_e = r["q_embeds_cpu"].to(device=device, dtype=dtype)
                if is_route_b_pre:
                    z_np = r["z_stack_cpu"].numpy().copy()  # (6, 256)
                    for t in range(1, 7):
                        z_np[t - 1] = apply_subspace_intervention_np(z_np[t - 1], bases[t], alpha)
                    z_t = torch.from_numpy(z_np).to(device=device, dtype=adapter.model.codec_in_proj.weight.dtype)
                    lat_e = adapter.model.codec_in_proj(z_t).to(dtype)
                else:
                    h_np = r["h_post_cpu"].numpy().copy()  # (6, 2048)
                    for t in range(1, 7):
                        h_np[t - 1] = apply_subspace_intervention_np(h_np[t - 1], bases[t], alpha)
                    lat_e = torch.from_numpy(h_np).to(device=device, dtype=dtype)
                seqs.append(torch.cat([q_e, lat_e, sep_emb[0]], dim=0))

            max_l = max(s.shape[0] for s in seqs)
            H = seqs[0].shape[1]
            B = len(seqs)
            pad_e = torch.zeros((B, max_l, H), device=device, dtype=dtype)
            pad_m = torch.zeros((B, max_l), device=device, dtype=torch.long)
            for b, s in enumerate(seqs):
                n = s.shape[0]
                pad_e[b, max_l - n :, :] = s
                pad_m[b, max_l - n :] = 1

            pred_ids = adapter.model.llm.generate(
                inputs_embeds=pad_e,
                attention_mask=pad_m,
                **gen_kwargs,
            )
            preds = adapter.tok.batch_decode(pred_ids, skip_special_tokens=True)
            for r, p_raw in zip(chunk, preds):
                ex = examples[int(r["idx"])]
                ext, _ = canonical_pred_str(p_raw, adapter.dataset)
                ext_out.append(ext)
                corr_out.append(bool(check_correct(ext, ex, adapter.dataset)))
    return corr_out, ext_out


def _run_route_b_idea2_projection(
    adapter,
    cached: Mapping[str, Any],
    sem_jsonl_path: Path,
    base_lat_pt_path: Path,
    loss_types: Sequence[str],
    energy_threshold: float,
) -> Dict[str, Any]:
    """Project Job 1144341 Route B Idea-2 Delta z_j = z_cf - z_base onto B_j vs B_j^{rand}."""
    import torch

    if not sem_jsonl_path.exists() or not base_lat_pt_path.exists():
        return {"status": "MISSING_1144341_ARTIFACTS"}

    sem_rows = [json.loads(ln) for ln in sem_jsonl_path.read_text().splitlines() if ln.strip()]
    base_pt = torch.load(base_lat_pt_path, map_location="cpu", weights_only=False)
    z_lists = base_pt["z_lists"]
    W_proj = cached["W_proj"]  # (2048, 256)

    ctok = adapter.ctok
    deltas_pre: List[np.ndarray] = []
    deltas_post: List[np.ndarray] = []
    deltas_reenc_pre: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []
    reenc_errs: List[float] = []

    with torch.no_grad():
        for r in sem_rows:
            idx = int(r["idx"])
            j = int(r["chunk_j"])
            t = int(r["t"])
            z_base = z_lists[idx][j].float().cpu().numpy().reshape(-1)
            cf_ids = ctok.encode(str(r["cf_chunk_txt"]), add_special_tokens=False)
            orig_ids = ctok.encode(str(r["orig_chunk_txt"]), add_special_tokens=False)
            z_cf = adapter.reencode_chunk_ids(cf_ids).cpu().numpy().reshape(-1)
            z_orig = adapter.reencode_chunk_ids(orig_ids).cpu().numpy().reshape(-1)
            reenc_errs.append(float(np.linalg.norm(z_orig - z_base)))
            dz = (z_cf - z_base).astype(np.float64)
            dz_r = (z_cf - z_orig).astype(np.float64)
            dh = (W_proj @ dz).astype(np.float64)
            deltas_pre.append(dz)
            deltas_reenc_pre.append(dz_r)
            deltas_post.append(dh)
            meta_rows.append(
                {
                    "idx": idx,
                    "t": t,
                    "chunk_j": j,
                    "has_unique_y_cf": bool(r.get("has_unique_y_cf")),
                    "outcome_class": str(r["semantic_edit"]["outcome_class"]),
                    "in_l6": len(z_lists[idx]) == 6,
                }
            )

    dz_arr = np.stack(deltas_pre, axis=0)
    dh_arr = np.stack(deltas_post, axis=0)
    t_vals = np.array([m["t"] for m in meta_rows])

    out: Dict[str, Any] = {
        "source_sem_jsonl": str(sem_jsonl_path),
        "n_rows": len(meta_rows),
        "t_counts": {str(int(tv)): int(np.sum(t_vals == tv)) for tv in sorted(set(t_vals.tolist()))},
        "n_in_l6": int(sum(1 for m in meta_rows if m["in_l6"])),
        "reenc_orig_minus_base_l2_mean": float(np.mean(reenc_errs)),
        "reenc_orig_minus_base_l2_median": float(np.median(reenc_errs)),
        "projections": {},
    }

    for sp, d_arr in (("pre_proj", dz_arr), ("post_proj", dh_arr)):
        out["projections"][sp] = {}
        for lt in loss_types:
            # Build B_t from ALL L >= t examples (and 2-fold out-of-sample so idx is excluded from its own SVD!)
            res_lt: Dict[str, Any] = {
                "by_t_insample": {},
                "by_t_oof2fold": {},
                "pooled_oof_by_outcome": {},
                "skipped_t_outside_cache": {},
                "n_covered_oof": 0,
            }
            oof_e_grad = np.zeros(len(meta_rows), dtype=np.float64)
            oof_e_rand = np.zeros(len(meta_rows), dtype=np.float64)
            oof_iso = np.zeros(len(meta_rows), dtype=np.float64)
            covered = np.zeros(len(meta_rows), dtype=bool)

            for tv in sorted(set(t_vals.tolist())):
                if int(tv) not in cached["grads"][sp][lt]:
                    res_lt["skipped_t_outside_cache"][str(int(tv))] = int(np.sum(t_vals == tv))
                    continue
                G_all = np.stack(cached["grads"][sp][lt][int(tv)], axis=0)
                idx_all = np.array(cached["rec_indices"][int(tv)], dtype=np.int64)
                B_in, k_in, _ = compute_gradient_subspace_np(G_all, energy_threshold=energy_threshold)
                sel = np.where(t_vals == tv)[0]
                res_lt["by_t_insample"][str(int(tv))] = project_deltas_onto_basis_np(
                    d_arr[sel], B_in, n_rand_draws=20, seed=7000 + 13 * int(tv)
                ) | {"n_grad_pool": int(G_all.shape[0])}

                # 2-fold split by example parity (idx % 2) so no example's gradient ever sits in its own B_t
                fold_ks: List[int] = []
                for fold in (0, 1):
                    tr_mask = (idx_all % 2) != fold
                    B_f, k_f, _ = compute_gradient_subspace_np(G_all[tr_mask], energy_threshold=energy_threshold)
                    fold_ks.append(int(k_f))
                    f_sel = [s_i for s_i in sel if (meta_rows[s_i]["idx"] % 2) == fold]
                    if not f_sel:
                        continue
                    pr = project_deltas_onto_basis_np(d_arr[f_sel], B_f, n_rand_draws=20, seed=9000 + 17 * int(tv) + fold)
                    for pos, s_i in enumerate(f_sel):
                        oof_e_grad[s_i] = pr["per_vec_energy_grad"][pos]
                        oof_e_rand[s_i] = pr["per_vec_energy_rand"][pos]
                        oof_iso[s_i] = k_f / float(B_f.shape[0])
                        covered[s_i] = True
                # Strip verbose per-vec arrays from insample json
                res_lt["by_t_insample"][str(int(tv))].pop("per_vec_energy_grad", None)
                res_lt["by_t_insample"][str(int(tv))].pop("per_vec_energy_rand", None)
                if np.any(covered & (t_vals == tv)):
                    cm = covered & (t_vals == tv)
                    res_lt["by_t_oof2fold"][str(int(tv))] = {
                        "n": int(cm.sum()),
                        "fold_ks": fold_ks,
                        "isotropic_expected_energy": float(oof_iso[cm].mean()),
                        "energy_frac_mean": float(oof_e_grad[cm].mean()),
                        "energy_frac_std_ddof1": float(oof_e_grad[cm].std(ddof=1)) if cm.sum() >= 2 else 0.0,
                        "rand_energy_frac_mean": float(oof_e_rand[cm].mean()),
                        "ratio_vs_rand": float(oof_e_grad[cm].mean() / max(1e-12, float(oof_e_rand[cm].mean()))),
                        "ratio_vs_isotropic": float(oof_e_grad[cm].mean() / max(1e-12, float(oof_iso[cm].mean()))),
                    }

            for group_name, pred_fn in (
                ("all_eligible", lambda m: True),
                ("unique_y_cf", lambda m: m["has_unique_y_cf"]),
                ("faithful_e2e", lambda m: m["has_unique_y_cf"] and m["outcome_class"] == "faithful_e2e"),
                ("operand_copied_error", lambda m: m["has_unique_y_cf"] and m["outcome_class"] == "operand_copied_error"),
                ("other_or_collapse", lambda m: m["has_unique_y_cf"] and m["outcome_class"] not in ("faithful_e2e", "operand_copied_error")),
            ):
                gm = np.array([covered[k] and pred_fn(meta_rows[k]) for k in range(len(meta_rows))], dtype=bool)
                if int(gm.sum()) == 0:
                    continue
                res_lt["pooled_oof_by_outcome"][group_name] = {
                    "n": int(gm.sum()),
                    "energy_frac_mean": float(oof_e_grad[gm].mean()),
                    "energy_frac_std_ddof1": float(oof_e_grad[gm].std(ddof=1)) if gm.sum() >= 2 else 0.0,
                    "rand_energy_frac_mean": float(oof_e_rand[gm].mean()),
                    "isotropic_expected_energy": float(oof_iso[gm].mean()),
                    "ratio_vs_rand": float(oof_e_grad[gm].mean() / max(1e-12, float(oof_e_rand[gm].mean()))),
                    "ratio_vs_isotropic": float(oof_e_grad[gm].mean() / max(1e-12, float(oof_iso[gm].mean()))),
                }
            res_lt["n_covered_oof"] = int(covered.sum())
            out["projections"][sp][lt] = res_lt
    return out


def run_model(
    model_key: str,
    model_name: str,
    out_dir: Path,
    loss_types: Sequence[str],
    batch_size: int = 16,
    max_n: Optional[int] = None,
) -> Dict[str, Any]:
    import torch
    from scripts.analyze_codi_redundancy import (
        benjamini_hochberg_fdr,
        exact_mcnemar_test,
        paired_bootstrap_ci,
    )
    from scripts.causal_latent_eval import (
        CODIAdapter,
        Phase2CoLaRAdapter,
        RouteBAdapter,
        load_dataset_splits,
        query_gpu_info,
    )

    spec = MODEL_SPECS[model_key]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    dtype = torch.bfloat16 if (device.type == "cuda" and cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    gpu_info = query_gpu_info()
    print(
        f"[rank5:{model_key}] job={os.environ.get('SLURM_JOB_ID', 'local')} host={gpu_info['hostname']} "
        f"gpu={gpu_info['gpu_name']} dtype={dtype} spec={spec}",
        flush=True,
    )

    splits = load_dataset_splits(spec["dataset"])
    examples = splits["test"][:max_n] if max_n else splits["test"]

    fam = spec["family"]
    if fam == "route_b":
        adapter = RouteBAdapter(model_key, spec, model_name, device=device, dtype=dtype)
    elif fam == "colar":
        adapter = Phase2CoLaRAdapter(model_key, spec, model_name, device=device, dtype=dtype)
    elif fam == "codi":
        adapter = CODIAdapter(model_key, spec, model_name, device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported family: {fam}")

    try:
        # Freeze all model weights so backward() only computes lat_leaf.grad (faster & less VRAM on V100).
        for p in adapter.model.parameters():
            p.requires_grad_(False)
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        cached = _extract_example_cache_and_grads(adapter, examples, loss_types=loss_types, max_t=6)
        l6_idxs = cached["l6_indices"]
        l6_records = [cached["records"][i] for i in l6_idxs]
        l6_set = set(l6_idxs)
        base_l6_corr = [bool(r["correct"]) for r in l6_records]
        base_l6_ext = [str(r["pred_ext"]) for r in l6_records]

        result: Dict[str, Any] = {
            "model_key": model_key,
            "spec": spec,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            **gpu_info,
            "dtype": str(dtype),
            "loss_types": list(loss_types),
            "alphas": list(ALPHAS),
            "energy_threshold": ENERGY_THRESHOLD,
            "n_test_total": cached["n_total"],
            "test_acc": cached["acc"],
            "n_l6": len(l6_idxs),
            "l6_base_acc": float(np.mean(base_l6_corr)) if base_l6_corr else None,
            "n_nonfinite_grads": cached["n_nonfinite_grads"],
            "codec_in_proj_bias_norm": cached["b_proj_norm"],
            "grad_scope_disclosure": (
                "Direct transformer-path gradient g_{i,t} = grad_{h_{i,t}} L_i holding other latent slots "
                "fixed on the cached baseline trajectory [Q, h_1..h_L, ###, target] (non-unrolled through latent_policy). "
                "On Route B, pre_proj (z in R^256) is bias-free; post_proj (h in R^2048) includes constant bias b."
            ),
            "spaces": {},
            "idea2_delta_z_projection": None,
        }

        ts = [1, 2, 3, 4, 5, 6]
        for sp in cached["spaces"]:
            sp_out: Dict[str, Any] = {"diagnostics_l6": {}, "diagnostics_all_L_ge_t": {}, "gold_vs_pred_align_l6": {}, "interventions_l6": {}}
            bases_l6_by_lt: Dict[str, Dict[int, np.ndarray]] = {}
            rands_l6_by_lt: Dict[str, Dict[int, np.ndarray]] = {}

            for lt in loss_types:
                # 1. Exact L=6 subspace (primary, matches Aswal fixed-K=6 geometry)
                g_l6 = {}
                h_l6 = {}
                for t in ts:
                    idxs_t = cached["rec_indices"][t]
                    pos_l6 = [pos for pos, ridx in enumerate(idxs_t) if ridx in l6_set]
                    g_l6[t] = np.stack([cached["grads"][sp][lt][t][p] for p in pos_l6], axis=0)
                    h_l6[t] = np.stack([cached["vecs"][sp][t][p] for p in pos_l6], axis=0)
                B_l6, Br_l6, diag_l6 = _compute_subspace_bundle(g_l6, h_l6, ts, ENERGY_THRESHOLD, seed_base=1000)
                bases_l6_by_lt[lt] = B_l6
                rands_l6_by_lt[lt] = Br_l6
                sp_out["diagnostics_l6"][lt] = diag_l6

                # 2. All L>=t pooled subspace diagnostics
                g_all = {t: np.stack(cached["grads"][sp][lt][t], axis=0) for t in ts}
                h_all = {t: np.stack(cached["vecs"][sp][t], axis=0) for t in ts}
                _, _, diag_all = _compute_subspace_bundle(g_all, h_all, ts, ENERGY_THRESHOLD, seed_base=2000)
                sp_out["diagnostics_all_L_ge_t"][lt] = diag_all

                # 3. Alpha intervention sweep on exact L=6 (GRAD vs QR-Rand)
                sweep_rows: List[Dict[str, Any]] = []
                p_vals_acc_gvr: List[float] = []
                p_vals_flip_gvr: List[float] = []
                a1_match = None
                for a in ALPHAS:
                    g_corr, g_ext = _batched_eval_intervened_l6(adapter, l6_records, examples, cached["sep_emb_cpu"], sp, B_l6, a, batch_size=batch_size)
                    r_corr, r_ext = _batched_eval_intervened_l6(adapter, l6_records, examples, cached["sep_emb_cpu"], sp, Br_l6, a, batch_size=batch_size)
                    if a == 1.0:
                        g_vs_b = sum(1 for x, y in zip(g_ext, base_l6_ext) if x == y) / max(1, len(base_l6_ext))
                        r_vs_b = sum(1 for x, y in zip(r_ext, base_l6_ext) if x == y) / max(1, len(base_l6_ext))
                        a1_match = {"grad_vs_bs1_base": g_vs_b, "rand_vs_bs1_base": r_vs_b}
                    g_flip_vec = [x != y for x, y in zip(g_ext, base_l6_ext)]
                    r_flip_vec = [x != y for x, y in zip(r_ext, base_l6_ext)]
                    mcn_acc_gvr = exact_mcnemar_test(g_corr, r_corr)
                    mcn_flip_gvr = exact_mcnemar_test([not x for x in g_flip_vec], [not x for x in r_flip_vec])
                    boot_acc_gvr = paired_bootstrap_ci(g_corr, r_corr, n_resamples=1000, seed=12345)
                    p_vals_acc_gvr.append(mcn_acc_gvr["p_exact"])
                    p_vals_flip_gvr.append(mcn_flip_gvr["p_exact"])
                    sweep_rows.append(
                        {
                            "alpha": float(a),
                            "grad_acc": float(np.mean(g_corr)),
                            "rand_acc": float(np.mean(r_corr)),
                            "grad_ans_flip_rate": float(np.mean(g_flip_vec)),
                            "rand_ans_flip_rate": float(np.mean(r_flip_vec)),
                            "grad_corr_flip_rate": float(np.mean([x != y for x, y in zip(g_corr, base_l6_corr)])),
                            "rand_corr_flip_rate": float(np.mean([x != y for x, y in zip(r_corr, base_l6_corr)])),
                            "mcnemar_acc_grad_vs_rand": mcn_acc_gvr,
                            "mcnemar_flip_grad_vs_rand": mcn_flip_gvr,
                            "boot_delta_rand_minus_grad": {
                                "delta": boot_acc_gvr["delta"],
                                "ci95": boot_acc_gvr["delta_ci95"],
                            },
                        }
                    )
                    print(
                        f"[rank5:{model_key}|{sp}|{lt}] alpha={a:5.1f} | "
                        f"acc G={np.mean(g_corr)*100:5.2f}% R={np.mean(r_corr)*100:5.2f}% | "
                        f"flip G={np.mean(g_flip_vec)*100:5.2f}% R={np.mean(r_flip_vec)*100:5.2f}% | "
                        f"p_flip={mcn_flip_gvr['p_exact']:.2e}",
                        flush=True,
                    )
                q_acc = benjamini_hochberg_fdr(p_vals_acc_gvr)
                q_flip = benjamini_hochberg_fdr(p_vals_flip_gvr)
                for row, qa, qf in zip(sweep_rows, q_acc, q_flip):
                    row["mcnemar_acc_grad_vs_rand"]["q_bh"] = float(qa)
                    row["mcnemar_flip_grad_vs_rand"]["q_bh"] = float(qf)
                sp_out["interventions_l6"][lt] = {"alpha1_noop_vs_bs1": a1_match, "sweep": sweep_rows}

            if "gold" in bases_l6_by_lt and "pred" in bases_l6_by_lt:
                align_by_t = {}
                ctrl_by_t = {}
                for t in ts:
                    Bg, Bp = bases_l6_by_lt["gold"][t], bases_l6_by_lt["pred"][t]
                    align_by_t[str(t)] = subspace_similarity_cos2_np(Bg, Bp)
                    R1 = qr_random_basis_np(Bg.shape[0], Bg.shape[1], seed=3300 + t)
                    R2 = qr_random_basis_np(Bp.shape[0], Bp.shape[1], seed=4400 + t)
                    ctrl_by_t[str(t)] = subspace_similarity_cos2_np(R1, R2)
                sp_out["gold_vs_pred_align_l6"] = {
                    "by_t": align_by_t,
                    "mean": float(np.mean(list(align_by_t.values()))),
                    "rand_control_by_t": ctrl_by_t,
                    "rand_control_mean": float(np.mean(list(ctrl_by_t.values()))),
                }
            result["spaces"][sp] = sp_out

        if model_key == "gsm8k_route_b" and cached["W_proj"] is not None:
            result["idea2_delta_z_projection"] = _run_route_b_idea2_projection(
                adapter,
                cached,
                Path("outputs/causal_audit/gsm8k_route_b_semantic.jsonl"),
                Path("outputs/causal_audit/gsm8k_route_b_baseline_latents_test.pt"),
                loss_types=loss_types,
                energy_threshold=ENERGY_THRESHOLD,
            )

        result["peak_vram_mb"] = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
        result["wall_sec"] = time.perf_counter() - t0
        result["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out_p = out_dir / f"{model_key}.json"
        _atomic_write_json(out_p, result)
        print(f"[rank5:{model_key}] DONE -> {out_p} | wall={result['wall_sec']:.1f}s peak_vram={result['peak_vram_mb']:.1f}MB", flush=True)
        return result
    finally:
        adapter.cleanup()


def main() -> None:
    p = argparse.ArgumentParser(description="Rank 5 Aswal et al. (2606.12689v2) gradient subspace + Idea-2 Delta z_j projection")
    p.add_argument("--models", nargs="+", required=True, choices=sorted(MODEL_SPECS.keys()))
    p.add_argument("--loss-types", nargs="+", default=["gold", "pred"], choices=["gold", "pred"])
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-n", type=int, default=None)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mk in args.models:
        if (out_dir / f"{mk}.json").exists():
            print(f"[rank5:{mk}] Skipping existing {out_dir / f'{mk}.json'}", flush=True)
            continue
        run_model(mk, args.model_name, out_dir, loss_types=args.loss_types, batch_size=args.batch_size, max_n=args.max_n)


if __name__ == "__main__":
    main()
