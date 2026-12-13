"""Unit tests for Atomic-Word + Tail-Commit Surprisal (tail_surprisal) and r_max=12 <EOC> compatibility."""
from __future__ import annotations

import inspect

import torch

from dlm.data.gsm8k_aug import GSM8KExample
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    _segment_step_tail_surprisal,
    calibrate_tail_surprisal_taus,
    compute_atomic_cut_mask,
    segment_by_tail_surprisal,
    spans_to_chunks,
    tokenize_steps_with_boundaries,
)
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec
from dlm.models.phase2_colar import Phase2CoLaR
from tests.test_dynamic_surprisal import _CharOffsetTokenizer, _TinyCausalLM


class _SubwordTokenizer(_CharOffsetTokenizer):
    """Tokenizer supporting pre-registered multi-char BPE pieces (e.g. '200', '0', '/.', '600')."""

    def __init__(self, multi_pieces):
        super().__init__()
        self.multi_pieces = sorted(set(multi_pieces), key=len, reverse=True)
        for p in self.multi_pieces:
            if p not in self.vocab:
                self.vocab[p] = 10 + len(self.vocab)

    def encode(self, text: str, add_special_tokens: bool = False):
        out = [self.bos_token_id] if add_special_tokens else []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for p in self.multi_pieces:
                if text.startswith(p, i):
                    matched = p
                    break
            if matched is not None:
                out.append(self.vocab[matched])
                i += len(matched)
            else:
                ch = text[i]
                if ch not in self.vocab:
                    self.vocab[ch] = 10 + len(self.vocab)
                out.append(self.vocab[ch])
                i += 1
        return out


def test_zero_template_regex_dependency():
    """Tail surprisal splitter must contain zero template-tag or equals string/regex constants."""
    import ast
    import textwrap

    for fn in (compute_atomic_cut_mask, _segment_step_tail_surprisal, segment_by_tail_surprisal, calibrate_tail_surprisal_taus):
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Ignore docstrings (Expr(Constant))
                if "<<" in node.value or ">>" in node.value:
                    raise AssertionError(f"Template bracket literal {node.value!r} found in {fn.__name__}")
                if node.value == "=":
                    raise AssertionError(f"Equals literal found in {fn.__name__}")


def test_atomic_word_and_number_snapping():
    """Never split multi-digit integers (2000), decimals (1.5, 5.5, .5), or alphanumeric words."""
    tok = _SubwordTokenizer(["<<", ">>", "30", "100", "200", "600", "/.", "un", "templated", "1,200"])

    # BPE-like <<30/100*2000=600>>: '200' + '0' must stay atomic and tail isolates '600>>'
    expr_ids = tok.encode("<<30/100*2000=600>>")
    expr_nlls = [11.5, 1.9, 6.9, 0.0, 0.35, 0.004, 0.0, 0.005, 0.75, 0.003]
    spans = segment_by_tail_surprisal(
        expr_nlls,
        tau_tail=0.004,
        tau_setup=40.0,
        r_min=2,
        r_tail_max=6,
        r_setup_max=12,
        step_end_cuts=set(),
        token_ids=expr_ids,
        tokenizer=tok,
    )
    chunks = [tok.decode(c) for c in spans_to_chunks(expr_ids, spans)]
    assert chunks == ["<<30/100*2000=", "600>>"], f"Got {chunks}"
    assert all(1 <= (b - a) <= 12 for a, b in spans)

    # Decimals & leading-dot decimals & words in char/subword tokenization
    nl_text = "untemplated 1.5 plus 2/.5 equals 5.5 and 1,200."
    nl_ids = tok.encode(nl_text)
    vc = compute_atomic_cut_mask(nl_ids, tokenizer=tok)
    pieces = [tok.decode([t]) for t in nl_ids]
    for c in vc:
        joined_left = "".join(pieces[:c])
        joined_right = "".join(pieces[c:])
        for atomic in ("untemplated", "1.5", ".5", "5.5", "1,200"):
            assert not (joined_left.endswith(atomic[:-1]) and joined_right.startswith(atomic[-1]))
            for k in range(1, len(atomic)):
                assert not (joined_left.endswith(atomic[:k]) and joined_right.startswith(atomic[k:])), (
                    f"Atomic span {atomic!r} split between {joined_left!r} and {joined_right!r}"
                )


def test_step_crossing_zero_and_rmax_12_on_aug_and_nl():
    """Verify step_crossing_rate == 0.0 and 1 <= chunk_len <= 12 across Aug & NL examples."""
    tok = _SubwordTokenizer(["<<", ">>", "200", "140", "600", "30", "100", "300", " cups", " food", " inches", " months"])
    aug_ex = GSM8KExample(
        question="Q?",
        steps=["<<1.5*2=3>>", "<<3+2.5=5.5>>", "<<30/100*2000=600>>", "<<2000-600=1400>>"],
        answer="1400",
        prompt="Q: Q?\n",
        target="",
    )
    nl_ex = GSM8KExample(
        question="Q?",
        steps=[
            "The second dog eats 1.5 x 2 = 3 cups of dog food.",
            "The third dog eats 3 + 2.5 = 5.5 cups of dog food.",
            "So Travis needs to pay $2000 - $600 = $1400.",
        ],
        answer="1400",
        prompt="Q: Q?\n",
        target="",
    )
    records = []
    for ex, is_nl in ((aug_ex, False), (nl_ex, True)):
        c_ids, cuts, _, _ = tokenize_steps_with_boundaries(ex.steps, tok, max_cot_len=160, is_nl=is_nl)
        nlls = [0.5 + (i % 5) * 0.4 for i in range(len(c_ids))]
        spans = segment_by_tail_surprisal(
            nlls,
            tau_tail=0.5,
            tau_setup=10.0,
            r_min=2,
            r_tail_max=6,
            r_setup_max=12,
            step_end_cuts=cuts,
            token_ids=c_ids,
            tokenizer=tok,
        )
        assert spans
        for a, b in spans:
            assert 1 <= (b - a) <= 12
            assert not any(a < c < b for c in cuts), f"Step boundary crossed in span {(a, b)} with cuts={cuts}"
        records.append((ex, is_nl, c_ids, nlls, cuts))

    # Calibration test
    cal_entries = [(c_ids, nlls, cuts) for (_, _, c_ids, nlls, cuts) in records]
    tt, ts, mean_l = calibrate_tail_surprisal_taus(
        cal_entries, tokenizer=tok, target_mean_chunks=7.0, r_min=2, r_tail_max=6, r_setup_max=12
    )
    assert tt >= 0.0 and ts >= 10.0 and mean_l > 0.0


def test_tail_surprisal_eoc_codec_and_colar_smoke():
    """Smoke test LLMLatentCodec(r_max=12), CodecTargetCoLaR, and Phase2CoLaR(colar_tail_surprisal)."""
    torch.manual_seed(0)
    tok = _SubwordTokenizer(["<<", ">>", "200", "600"])
    ex = GSM8KExample(
        question="200*3?",
        steps=["<<30/100*2000=600>>", "<<600*1=600>>"],
        answer="600",
        prompt="Q: 200*3?\n",
        target="",
    )
    c_ids, cuts, _, _ = tokenize_steps_with_boundaries(ex.steps, tok, max_cot_len=64, is_nl=False)
    nlls = [1.0] * len(c_ids)
    from dlm.data.surprisal_chunking import make_example_cache_key

    store = SurprisalChunkStore.from_records(
        [{"key": make_example_cache_key(ex.prompt, ex.steps, is_nl=False), "c_ids": c_ids, "nlls": nlls, "step_cuts": sorted(cuts)}]
    )

    cfg = LLMCodecConfig(
        R=5,
        d_z=16,
        max_cot_len=64,
        chunk_strategy="tail_surprisal",
        chunk_local=True,
        chunk_local_decode=True,
        use_eoc_codec=True,
        k_pool_queries=4,
        r_min=2,
        r_tail_max=6,
        r_max=12,
        surprisal_tau=0.5,
        surprisal_tau_setup=40.0,
    )
    codec = LLMLatentCodec(_TinyCausalLM(vocab_size=256, hidden_size=32), _TinyCausalLM(vocab_size=256, hidden_size=32), cfg)
    chunks = store.get_chunks(
        ex.prompt, ex.steps, strategy="tail_surprisal", tau=0.5, r_min=2, r_max=12, is_nl=False, tokenizer=tok, tau_setup=40.0, r_tail_max=6
    )
    assert all(1 <= len(ch) <= 12 for ch in chunks)
    loss, rec, _ = codec.compute_chunk_local_loss(chunks, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id)
    assert torch.isfinite(loss) and torch.isfinite(rec)
    z_std = codec.encode_chunk_list_standardized(chunks, pad_id=tok.pad_token_id)
    assert z_std.shape == (len(chunks), 16)

    gen = CodecTargetCoLaR(
        llm=_TinyCausalLM(vocab_size=256, hidden_size=32),
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=tok,
        max_cot_len=64,
        surprisal_store=store,
    )
    out_g = gen([ex.question], [" ".join(ex.steps)], [ex.answer], prompts=[ex.prompt], step_lists=[ex.steps])
    assert torch.isfinite(out_g["total_loss"])

    colar = Phase2CoLaR(
        llm=_TinyCausalLM(vocab_size=256, hidden_size=32),
        tokenizer=tok,
        system="colar_tail_surprisal",
        chunk_strategy="tail_surprisal",
        r_min=2,
        r_max=12,
        r_tail_max=6,
        surprisal_store=store,
        surprisal_tau=0.5,
        surprisal_tau_setup=40.0,
    )
    out_c = colar([ex.question], ["\n".join(ex.steps)], [ex.answer], prompts=[ex.prompt], step_lists=[ex.steps])
    assert torch.isfinite(out_c["total_loss"])
