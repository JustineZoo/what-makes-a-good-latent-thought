"""Saved files can verify arithmetic independently of the execution that made them."""
import hashlib
from pathlib import Path

import pytest
import torch

from scripts import check_saved_panels as panels, results_book as book


def test_template_grid_is_complete_and_ordered():
    meta = [dict(orig_idx=i, original_id=i//50, instance=i%50) for i in range(5000)]
    assert panels.groups(meta)["instance"][1] == list(range(1, 5000, 50))
    with pytest.raises(ValueError, match="grid"):
        panels.groups(meta[:-1] + [meta[0]])
    with pytest.raises(ValueError, match="metadata"):
        panels.groups(meta[::-1])
    with pytest.raises(ValueError, match="sizes"):
        panels.groups(meta[:-1] + [dict(meta[-1], instance=50)])


def test_stale_group_statistics():
    stats = dict(mean=.5, std_ddof0=.5, std_ddof1=2**-.5)
    panels.check_stats([0, 1], stats)
    for name in stats:
        with pytest.raises(ValueError, match="spread"):
            panels.check_stats([0, 1], dict(stats, **{name: float("nan")}))
    with pytest.raises(ValueError):
        panels.check_stats([0, 1], dict(stats, std_ddof1=.5))


def test_balanced_tensor_excludes_other_lengths_and_detects_wrong_denominator():
    z = torch.tensor([[-1.], [1.]] * 3)
    data = [z-1, z+1, torch.ones(5, 1)*1000]
    shares = dict(n_examples=2, n_pairs=12, share_time=.5, share_inst=.5, share_resid=0.)
    assert panels.variance(data, [6, 6, 5], shares) == 2
    for edit in (dict(n_examples=3), dict(n_pairs=17), dict(share_time=.49), dict(share_inst=.1),
                 dict(share_resid=1.)):
        with pytest.raises(ValueError):
            panels.variance(data, [6, 6, 5], dict(shares, **edit))
    with pytest.raises(ValueError, match="misalignment"):
        panels.variance(data, [5, 6, 6], shares)
    with pytest.raises(ValueError, match="degenerate"):
        panels.variance([z*0, z*0], [6, 6], shares)


def test_interaction_only():
    z = torch.tensor([[-1.], [1.]] * 3)
    shares = dict(n_examples=2, n_pairs=12, share_time=0., share_inst=0., share_resid=1.)
    assert panels.variance([z, -z], [6, 6], shares) == 2


def test_baseline_identity_includes_raw_prediction_and_length():
    row = dict(idx=0, question_sha256=hashlib.sha256(b"two words").hexdigest(), gold_ans="x",
               pred_ans="x", pred_raw=" x", correct=True, n_latent_pred=6)
    arm = dict(row, n_latent_base=6)
    pairs = [("two   words", "x")]
    panels.check_base([row], pairs, [arm])
    for bad in (dict(idx=1), dict(pred_raw="x"), dict(gold_ans="y"), dict(n_latent_base=3)):
        with pytest.raises(ValueError, match="unpaired"):
            panels.check_base([row], pairs, [dict(arm, **bad)])
    with pytest.raises(ValueError, match="question"):
        panels.check_base([row], [("other", "x")], [arm])


def test_ledger_cannot_promote_or_drift(monkeypatch):
    text = Path("results_log.md").read_text()
    assert "[VERIFIED — CURRENT]" not in "".join(book.panel_ledger())
    for claim in ("tensor shares checked", "before smoke failures", "Variance jobs 1145187"):
        assert claim in text
        with pytest.raises(ValueError):
            book.check_document(text.replace(claim, "current execution"))
    monkeypatch.setattr(panels, "source", lambda: "0"*64)
    with pytest.raises(ValueError, match="stale saved panel"):
        book.panel_ledger()


def test_changed_producer_rejected(monkeypatch):
    record = panels.run.read(panels.RECORD)
    record["redundancy"]["gsm8k_route_b_s0"]["arms"][0] = "1000000"
    monkeypatch.setattr(panels, "collect", lambda *_: record)
    with pytest.raises(ValueError, match="changed panel evidence"):
        panels.check(Path("."), {})
