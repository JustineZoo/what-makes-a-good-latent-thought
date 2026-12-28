"""Unit tests for scripts/rank5_grad_subspace.py."""
from __future__ import annotations

import numpy as np

from scripts.rank5_grad_subspace import (
    MODEL_SPECS,
    apply_subspace_intervention_np,
    compute_gradient_subspace_np,
    project_deltas_onto_basis_np,
    qr_random_basis_np,
    subspace_similarity_cos2_np,
)


def test_model_specs_required_adapter_keys() -> None:
    req = {"family", "dataset", "run_dir", "ckpt_file", "max_new_tokens", "max_k_cap"}
    for mk, spec in MODEL_SPECS.items():
        missing = req - set(spec.keys())
        assert not missing, f"{mk} missing keys: {missing}"


def test_compute_gradient_subspace_rank_and_orthonormality() -> None:
    rng = np.random.RandomState(0)
    # Construct rank-2 matrix in R^10 with 99% energy in first 2 dims
    A = np.zeros((40, 10))
    A[:, 0] = rng.randn(40) * 10.0
    A[:, 1] = rng.randn(40) * 5.0
    A[:, 2:] = rng.randn(40, 8) * 0.05
    B, k, cum = compute_gradient_subspace_np(A, energy_threshold=0.95)
    assert k == 2
    assert B.shape == (10, 2)
    assert np.allclose(B.T @ B, np.eye(2), atol=1e-10)
    assert cum[1] >= 0.95


def test_intervention_alpha_identities() -> None:
    rng = np.random.RandomState(1)
    B = qr_random_basis_np(8, 3, seed=42)
    h = rng.randn(8)
    # alpha=1 is exact identity
    assert np.allclose(apply_subspace_intervention_np(h, B, 1.0), h, atol=1e-12)
    # alpha=0 kills projection onto span(B) exactly
    h0 = apply_subspace_intervention_np(h, B, 0.0)
    assert np.allclose(B.T @ h0, 0.0, atol=1e-12)
    # alpha=5 scales parallel component by 5 and leaves orthogonal unchanged
    h5 = apply_subspace_intervention_np(h, B, 5.0)
    assert np.allclose(B.T @ h5, 5.0 * (B.T @ h), atol=1e-12)
    assert np.allclose(h5 - B @ (B.T @ h5), h - B @ (B.T @ h), atol=1e-12)


def test_stability_and_delta_projection() -> None:
    B = qr_random_basis_np(32, 4, seed=7)
    assert np.isclose(subspace_similarity_cos2_np(B, B), 1.0, atol=1e-10)
    # Vector strictly inside span(B) has energy_frac == 1.0 >> k/D = 0.125
    deltas_in = np.array([B @ np.array([1.0, -2.0, 0.5, 0.3])])
    res = project_deltas_onto_basis_np(deltas_in, B, n_rand_draws=10, seed=11)
    assert np.isclose(res["energy_frac_mean"], 1.0, atol=1e-10)
    assert np.isclose(res["isotropic_expected_energy"], 4.0 / 32.0, atol=1e-12)
    assert res["ratio_vs_isotropic"] > 7.9


def test_no_vecs_indexed_by_loss_type() -> None:
    from pathlib import Path

    src = Path("scripts/rank5_grad_subspace.py").read_text()
    assert 'cached["vecs"][sp][lt]' not in src
    assert 'cached["vecs"][sp][t]' in src


def test_idea2_projection_skips_missing_t() -> None:
    from pathlib import Path

    src = Path("scripts/rank5_grad_subspace.py").read_text()
    assert 'if int(tv) not in cached["grads"][sp][lt]:' in src
    assert '"skipped_t_outside_cache"' in src
    assert 'res_lt["n_covered_oof"] = int(covered.sum())' in src
