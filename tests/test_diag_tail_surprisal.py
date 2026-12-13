"""Unit tests for CPU-only tail_surprisal diagnostic script."""
from __future__ import annotations

from dlm.data.gsm8k_aug import GSM8KExample
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    make_example_cache_key,
    tokenize_steps_with_boundaries,
)
from scripts.diag_tail_surprisal import (
    audit_gsm8k_aug,
    audit_gsm8k_nl,
    classify_aug_tail_boundary,
    format_diagnostic_report,
    locate_nl_target_number_tokens,
    segment_by_peak_anchored_tail,
    simulate_regime_grid,
)
from tests.test_tail_surprisal import _SubwordTokenizer


class _ExactOffsetSubwordTokenizer(_SubwordTokenizer):
    """SubwordTokenizer whose `offset_mapping` matches exact subword character spans."""

    def __call__(self, text, return_tensors=None, add_special_tokens=False, padding=False, return_offsets_mapping=False):
        if isinstance(text, str) and return_offsets_mapping:
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            offs = []
            cur = 0
            for tid in ids:
                pc = self.decode([tid], skip_special_tokens=False)
                offs.append((cur, cur + len(pc)))
                cur += len(pc)
            return {"input_ids": ids, "offset_mapping": offs}
        return super().__call__(
            text,
            return_tensors=return_tensors,
            add_special_tokens=add_special_tokens,
            padding=padding,
            return_offsets_mapping=return_offsets_mapping,
        )


def test_classify_aug_tail_boundary():
    assert classify_aug_tail_boundary("<<2/.5=", "4>>") == "clean_after_eq"
    assert classify_aug_tail_boundary("<<4-2", "=2>>") == "clean_at_eq"
    assert classify_aug_tail_boundary("<<12*", "10=120>>") == "before_eq_operand_only"
    assert classify_aug_tail_boundary("<<5", "*3=15>>") == "before_eq_with_op"
    assert classify_aug_tail_boundary("<<5=5", ">>") == "other"


def test_locate_nl_target_number_tokens_and_peak_anchored_tail():
    tok = _SubwordTokenizer(["So", " he", " pays", " 100", "*", "3", "=$", "300", " per", " year", " 5.5", " cups", "."])
    step = "So he pays 100*3=$300 per year"
    ids = tok.encode(step)
    pieces = [tok.decode([t]) for t in ids]
    loc = locate_nl_target_number_tokens(pieces)
    assert loc is not None
    assert loc["num_str"] == "300"
    assert loc["source"] == "after_eq"
    assert loc["trailing_tokens"] == 2

    # High NLL on ' per' causes backward tail scan to stop before ' per year';
    # peak-anchored tail must keep '300' inside the tail chunk.
    nlls = [1.0] * len(ids)
    nlls[-2] = 0.35  # ' per'
    nlls[-1] = 0.003  # ' year'
    nlls[-3] = 0.05   # '300'
    spans_keep = segment_by_peak_anchored_tail(
        nlls,
        pieces,
        tau_tail=0.005,
        tau_setup=37.0,
        r_min=2,
        r_tail_max=6,
        r_setup_max=12,
        trim_short_stopwords=False,
    )
    ta, tb = spans_keep[-1]
    assert ta <= int(loc["t_lo"]) and int(loc["t_hi"]) <= tb

    # Strict-trim variant splits ' per year' off while still keeping '300' out of setup[0]
    spans_trim = segment_by_peak_anchored_tail(
        nlls,
        pieces,
        tau_tail=0.005,
        tau_setup=37.0,
        r_min=2,
        r_tail_max=6,
        r_setup_max=12,
        trim_short_stopwords=True,
    )
    assert len(spans_trim) >= 2
    assert all(1 <= b - a <= 12 for a, b in spans_trim)
    assert "".join(pieces[spans_trim[-1][0] : spans_trim[-1][1]]) == " per year"
    assert "300" in "".join(pieces[spans_trim[-2][0] : spans_trim[-2][1]])

    assert locate_nl_target_number_tokens(["Therefore", ",", " Mrs", "."]) is None


def test_end_to_end_diag_audits_and_report():
    tok = _ExactOffsetSubwordTokenizer(["<<", ">>", "100", "200", "300", "32", " per", " year", " cups", "12", "10", "120"])
    aug_ex = GSM8KExample(
        question="Q",
        steps=["<<32=32>>", "<<12*10=120>>", "<<100*3=300>>"],
        answer="300",
        prompt="Q\n",
        target="",
    )
    nl_ex = GSM8KExample(
        question="Q",
        steps=["He pays 100*3=$300 per year.", "She gets 2 cups."],
        answer="300",
        prompt="Q\n",
        target="",
    )

    aug_ids, aug_cuts, _, _ = tokenize_steps_with_boundaries(aug_ex.steps, tok, max_cot_len=160, is_nl=False)
    nl_ids, nl_cuts, _, _ = tokenize_steps_with_boundaries(nl_ex.steps, tok, max_cot_len=512, is_nl=True)

    aug_store = SurprisalChunkStore.from_records(
        [
            {
                "key": make_example_cache_key(aug_ex.prompt, aug_ex.steps, is_nl=False),
                "c_ids": aug_ids,
                "nlls": [0.001 if i >= len(aug_ids) - 2 else 0.5 for i in range(len(aug_ids))],
                "step_cuts": sorted(aug_cuts),
            }
        ]
    )
    nl_store = SurprisalChunkStore.from_records(
        [
            {
                "key": make_example_cache_key(nl_ex.prompt, nl_ex.steps, is_nl=True),
                "c_ids": nl_ids,
                "nlls": [0.5] * len(nl_ids),
                "step_cuts": sorted(nl_cuts),
            }
        ]
    )

    aug_res = audit_gsm8k_aug(aug_store, tok, tau_tail=0.005, tau_setup=37.158, collect_examples=True)
    nl_res = audit_gsm8k_nl(nl_store, tok, tau_tail=0.005, tau_setup=37.158, raw_steps_per_ex=[2], collect_examples=True)
    sim_res = simulate_regime_grid(aug_store, nl_store, tok, baseline_tau_tail=0.005, baseline_tau_setup=37.158)

    assert aug_res["step_crossing_rate"] == 0.0
    assert nl_res["step_crossing_rate"] == 0.0
    assert aug_res["short_and_single_number_steps"]["single_num_lhs_steps"] == 1

    report = {
        "meta": {"tau_tail": 0.005, "tau_setup": 37.158, "r_min": 2, "r_tail_max": 6, "r_setup_max": 12, "wall_clock_sec": 0.1},
        "gsm8k_aug": {"validation": aug_res, "test": aug_res},
        "gsm8k_nl": {"validation": nl_res, "test": nl_res},
        "regime_simulation": sim_res,
    }
    txt = format_diagnostic_report(report)
    assert "TAIL-SURPRISAL CPU DIAGNOSTIC REPORT" in txt
    assert "GSM8K-Aug Boundary" in txt
    assert "GSM8K-Aug-NL Prose Result-Capture" in txt
