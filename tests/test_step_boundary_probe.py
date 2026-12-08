"""Unit tests for Phase 1b step-boundary split vs. whole accuracy breakdown."""
from __future__ import annotations

from dlm.data.gsm8k_aug import GSM8KExample
from dlm.eval.step_boundary_probe import (
    classify_steps_against_chunks,
    compute_step_token_spans,
    score_steps_split_vs_whole,
)


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(ch) for ch in text]


def test_step_spans_and_split_classification():
    tok = _DummyTok()
    steps = ["<<1+1=2>>", "<<2+3=5>>"]
    spans = compute_step_token_spans(steps, tok)
    assert spans == [(0, 9), (9, 19)]

    # At c=10: chunk 0 is [0..10) containing step 0 + char 9 (' ') of step 1; step 0 is unsplit, step 1 spans [9,19) -> split
    info = classify_steps_against_chunks(spans, c=10)
    assert info["n_chunks"] == 2
    assert info["n_crossing_chunks"] == 1
    assert info["step_tags"][0]["is_split"] is False
    assert info["step_tags"][0]["is_contaminated"] is True
    assert info["step_tags"][1]["is_split"] is True

    # At c=1: every step has length >= 9 so every chunk belongs to 1 step (0 crossing chunks), yet all steps split across chunks
    info1 = classify_steps_against_chunks(spans, c=1)
    assert info1["n_crossing_chunks"] == 0
    assert all(t["is_split"] for t in info1["step_tags"])


def test_score_steps_split_vs_whole_tallies():
    tok = _DummyTok()
    # Build two steps: first fits inside c=5? Use length 4 step + length 6 step -> at c=5, step 0 [0,4) unsplit & clean, step 1 [4,11) split!
    ex = GSM8KExample(question="q", steps=["<<1=1>>", "<<2+2=4>>"], answer="4", prompt="p", target="t")
    # step 0 len = 7 ("<<1=1>>"), step 1 len = 10 (" <<2+2=4>>") -> spans [(0, 7), (7, 17)]. At c=8: step 0 unsplit, step 1 split!
    res = score_steps_split_vs_whole(["<<1=1>> <<2+2=999>>"], [ex], tok, c=8)
    assert res["unsplit_total"] == 1 and res["unsplit_correct"] == 1
    assert res["split_total"] == 1 and res["split_correct"] == 0
    assert res["unsplit_acc"] == 1.0 and res["split_acc"] == 0.0


def test_slice_fr_latents_masks_post_eol_vectors():
    import pytest
    torch = pytest.importorskip("torch")
    from dlm.eval.colar_probe import slice_fr_latents

    fr_raw = torch.ones((2, 4, 3))
    fr_raw[0, 2:] = 9.0
    fr_raw[1, 1:] = 9.0
    fr_mask = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.long)
    sliced = slice_fr_latents(fr_raw, fr_mask, max_latents=5)
    assert sliced.shape == (2, 5, 3)
    assert torch.all(sliced[0, :2] == 1.0) and torch.all(sliced[0, 2:] == 0.0)
    assert torch.all(sliced[1, :1] == 1.0) and torch.all(sliced[1, 1:] == 0.0)
