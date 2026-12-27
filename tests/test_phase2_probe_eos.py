"""Targeted CPU unit tests for EOS-aware probe truncation and residual rescore Phase 3 formatting."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from dlm.data.gsm8k_aug import GSM8KExample
from dlm.eval.colar_probe import truncate_at_first_eos
from dlm.eval.eval_codi_probe import evaluate_codi_probe
from dlm.eval.eval_phase2_suite import _build_aligned_probe_batch, evaluate_colar_probe_on_model, resolve_probe_out_name
from dlm.eval.gsm8k_metrics import compute_step_decodability
from scripts.run_residual_rescores import compute_valid_step_rate, format_prontoqa_proof_summary_line


def test_truncate_at_first_eos_variants_and_collisions():
    assert truncate_at_first_eos([10, 11, 2, 12, 2, 13], eos_id=2) == [10, 11]
    assert truncate_at_first_eos(torch.tensor([10, 11, 9, 12]), eos_id=[2, 9]) == [10, 11]
    assert truncate_at_first_eos((10, 11, 12), eos_id=(2, 9)) == [10, 11, 12]
    assert truncate_at_first_eos([10, 11, 12], eos_id=None) == [10, 11, 12]
    # Guard against bos_id accidentally appearing in an EOS list
    assert truncate_at_first_eos([1, 10, 11, 2, 12], eos_id=[1, 2], bos_id=1) == [1, 10, 11]
    assert truncate_at_first_eos([1, 10, 11], eos_id=1, bos_id=1) == [1, 10, 11]
    # EOS equal to pad_id must still stop (never excluded as pad)
    assert truncate_at_first_eos([10, 11, 0, 12], eos_id=0, bos_id=1) == [10, 11]
    # First-token EOS returns empty sequence
    assert truncate_at_first_eos([2, 10, 11], eos_id=2) == []


class _DummyTok:
    def __init__(self, eos_id: int, pad_id: int, bos_id: int = 1, vocab: dict[int, str] | None = None):
        self.eos_token_id = eos_id
        self.pad_token_id = pad_id
        self.bos_token_id = bos_id
        self._vocab = vocab or {}

    def encode(self, text: str, add_special_tokens: bool = False):
        return [4]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t in (self.eos_token_id, self.pad_token_id, self.bos_token_id):
                continue
            out.append(self._vocab.get(t, ""))
        return "".join(out)


class _DummyPhase2Model(torch.nn.Module):
    def __init__(self, tok: _DummyTok, chunks_per_ex: list[list[list[int]]], hidden: int = 8):
        super().__init__()
        self.tokenizer = tok
        self.thinking_separator_id = 3
        self.llm = torch.nn.Linear(hidden, hidden)
        self._emb = torch.nn.Embedding(64, hidden)
        self._chunks = chunks_per_ex
        self._hidden = hidden

    def get_input_embeddings(self):
        return self._emb

    def compress_steps_batch(self, steps_strs, answer_sep_embed, questions=None, prompts=None, step_lists=None):
        bsz = len(steps_strs)
        max_c = max(len(c) for c in self._chunks[:bsz])
        embeds = torch.zeros((bsz, max_c, self._hidden))
        mask = torch.zeros((bsz, max_c), dtype=torch.long)
        for b in range(bsz):
            mask[b, : len(self._chunks[b])] = 1
        return embeds, mask, None, None

    def build_chunks_for_batch(self, steps_strs, questions=None, prompts=None, step_lists=None):
        return self._chunks[: len(steps_strs)]

    def teacher_forced_latents(self, questions, steps_strs, answers, prompts=None, step_lists=None):
        bsz = len(questions)
        z = torch.zeros((bsz, 2, self._hidden))
        return z, z, torch.ones((bsz, 2), dtype=torch.long)

    def latent_generate(self, questions, max_n_latent_forward=64, max_new_tokens=1, latent_temperature=0.0, greedy_eol=True, return_latent_info=True):
        bsz = len(questions)
        n_lat = torch.full((bsz, 1), 2, dtype=torch.long)
        return torch.zeros((bsz, 1), dtype=torch.long), n_lat, torch.zeros((bsz, 2, self._hidden)), None


def test_build_aligned_probe_batch_preserves_eos_when_eos_equals_pad():
    # pad_id == eos_id == 0: appended EOS label MUST stay 0 (NOT masked to -100)
    tok = _DummyTok(eos_id=0, pad_id=0)
    chunks = [
        [[10], [11, 12], [13]],     # ch[1:] len=3 + EOS -> 4
        [[20], [21]],               # ch[1:] len=1 + EOS -> 2 (padded with -100, -100)
        [[30]],                     # empty ch[1:] -> [0] (EOS only)
    ]
    model = _DummyPhase2Model(tok, chunks)
    exs = [
        GSM8KExample(prompt="q1", question="q1", steps=["<<1+1=2>>"], answer="2", target="<<1+1=2>>\n#### 2"),
        GSM8KExample(prompt="q2", question="q2", steps=["<<2+2=4>>"], answer="4", target="<<2+2=4>>\n#### 4"),
        GSM8KExample(prompt="q3", question="q3", steps=["<<3+3=6>>"], answer="6", target="<<3+3=6>>\n#### 6"),
    ]
    _, labels, max_l = _build_aligned_probe_batch(model, exs, max_cot_len=16, device=torch.device("cpu"), append_eos=True)
    assert max_l == 4
    assert labels[0].tolist() == [11, 12, 13, 0]
    assert labels[1].tolist() == [21, 0, -100, -100]
    assert labels[2].tolist() == [0, -100, -100, -100]

    # When content exceeds max_cot_len - 1, reserves final slot for EOS instead of dropping it
    _, labels_cap, max_l_cap = _build_aligned_probe_batch(model, [exs[0]], max_cot_len=3, device=torch.device("cpu"), append_eos=True)
    assert max_l_cap == 3
    assert labels_cap[0].tolist() == [11, 12, 0]


def test_evaluate_colar_probe_eos_stop_uses_fixed_out_len_and_truncates_at_eos():
    vocab = {4: "<<1+1=2>>", 5: " <<9+9=18>>"}
    tok = _DummyTok(eos_id=2, pad_id=2, vocab=vocab)
    chunks = [[[10], [4]]]
    model = _DummyPhase2Model(tok, chunks)
    seen_out_lens: list[int] = []

    class _FakeProbe(torch.nn.Module):
        def forward(self, z_embeds, out_len: int):
            seen_out_lens.append(out_len)
            logits = torch.full((z_embeds.shape[0], out_len, 16), -10.0)
            # Emit good step (4), EOS (2), then trailing bogus step (5)
            logits[:, 0, 4] = 10.0
            if out_len > 1:
                logits[:, 1, 2] = 10.0
            if out_len > 2:
                logits[:, 2:, 5] = 10.0
            return logits

    exs = [GSM8KExample(prompt="q", question="q", steps=["<<1+1=2>>"], answer="2", target="<<1+1=2>>\n#### 2")]
    res_eos = evaluate_colar_probe_on_model(
        model, _FakeProbe(), exs, batch_size=1, max_cot_len=12, max_n_latent_forward=8, eos_stop=True, probe_out_len=10
    )
    assert seen_out_lens == [10, 10, 10]  # fixed cap, NOT batch-max gold length (2)
    assert res_eos["free_running_decodability"]["n_pred_steps"] == 1
    assert res_eos["free_running_decodability"]["problem_full_step_decodability"] == 1.0
    assert res_eos["tail_diagnostics"]["n_hit_eos"]["fr"] == 1
    assert "recon_gold_len_diag" in res_eos and "tf_gold_len_diag" in res_eos
    assert "fr_gold_len_diag" not in res_eos

    # Without EOS stop, bogus trailing step (5) pollutes n_pred_steps (2 instead of 1)
    # Use a 2-example batch where max gold len > 2 so unmasked decoding reads token 2 (bogus step 5)
    model2 = _DummyPhase2Model(tok, [[[10], [4, 4, 4]]])
    res_old = evaluate_colar_probe_on_model(
        model2, _FakeProbe(), exs, batch_size=1, max_cot_len=12, max_n_latent_forward=8, eos_stop=False
    )
    assert res_old["free_running_decodability"]["n_pred_steps"] == 2
    assert res_old["free_running_decodability"]["problem_full_step_decodability"] == 0.0


def test_evaluate_codi_probe_eos_stop_truncates_trailing_steps():
    vocab = {4: "<<1+1=2>>", 5: " <<9+9=18>>"}
    tok = _DummyTok(eos_id=2, pad_id=0, vocab=vocab)

    class _DummyCODI(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.llm = torch.nn.Linear(4, 4)
            self.tokenizer = tok
            self.n_latents = 6

        def extract_student_latents(self, questions):
            return torch.zeros((len(questions), 6, 4))

    seen_lens: list[int] = []

    class _FakeProbe(torch.nn.Module):
        def forward(self, latents, out_len: int):
            seen_lens.append(out_len)
            logits = torch.full((latents.shape[0], out_len, 16), -10.0)
            logits[:, 0, 4] = 10.0
            logits[:, 1, 2] = 10.0  # EOS
            if out_len > 2:
                logits[:, 2:, 5] = 10.0  # bogus trailing step
            return logits

    ex = GSM8KExample(prompt="q", question="q", steps=["<<1+1=2>>"], answer="2", target="<<1+1=2>>\n#### 2")
    # Force ProbeTraceDataset encode method
    tok.encode = lambda s, add_special_tokens=False: [4, 4, 4, 4]
    res_old = evaluate_codi_probe(_DummyCODI(), _FakeProbe(), [ex], batch_size=1, max_cot_len=12, eos_stop=False)
    res_new = evaluate_codi_probe(_DummyCODI(), _FakeProbe(), [ex], batch_size=1, max_cot_len=12, eos_stop=True, fixed_out_len=10)
    assert seen_lens == [5, 10]
    assert res_old["free_running_decodability"]["n_pred_steps"] == 4
    assert res_new["free_running_decodability"]["n_pred_steps"] == 1
    assert math.isclose(res_new["n_pred_over_n_gold"], 1.0)
    assert res_new["n_hit_eos"] == 1


def test_residual_rescores_phase3_format_no_keyerror():
    dec_nonzero = compute_step_decodability("<<2+3=5>> <<5*4=99>>", ["<<2+3=5>>", "<<5*4=20>>"])
    assert "valid_step_rate" not in dec_nonzero  # reproduces the 1154743 KeyError condition
    assert math.isclose(compute_valid_step_rate(dec_nonzero), 0.5)
    line = format_prontoqa_proof_summary_line(0.5, dec_nonzero, "Answer: True", "True", "True")
    assert "ValidStep=50.00%" in line and "FR StepExact=50.00%" in line

    dec_zero = compute_step_decodability("no valid equations here", ["<<2+3=5>>"])
    assert dec_zero["n_pred_steps"] == 0
    assert compute_valid_step_rate(dec_zero) == 0.0
    line_zero = format_prontoqa_proof_summary_line(0.0, dec_zero, "Answer: False", "False", "True")
    assert "ValidStep=0.00%" in line_zero


def test_resolve_probe_out_name_safe():
    import pytest

    assert resolve_probe_out_name(False, None) == "probe_decomposition.json"
    assert resolve_probe_out_name(True, None) == "probe_decomposition_eos_fixed.json"
    assert resolve_probe_out_name(True, "probe_decomposition_eos_s8000.json") == "probe_decomposition_eos_s8000.json"
    for bad in ("", "../evil.json", "sub/a.json", "a\\b.json", ".."):
        with pytest.raises(ValueError):
            resolve_probe_out_name(True, bad)


def test_probe_trace_dataset_reserves_eos_slot():
    from dlm.eval.colar_probe import ProbeTraceDataset

    tok = _DummyTok(eos_id=2, pad_id=0, vocab={4: "x"})
    long_tokens = list(range(10, 230))  # 220 tokens >= max_cot_len=192
    tok.encode = lambda s, add_special_tokens=False: long_tokens

    ex = GSM8KExample(prompt="q", question="q", steps=["long"], answer="1", target="long\n#### 1")
    ds = ProbeTraceDataset([ex], tok, max_cot_len=192)
    assert len(ds) == 1
    t_ids, _ = ds[0]
    assert len(t_ids) == 192
    assert t_ids[-1] == 2
    assert t_ids[:-1] == long_tokens[:191]

    # When eos_token_id is None, keep full max_cot_len tokens without appending None
    tok_no_eos = _DummyTok(eos_id=0, pad_id=0, vocab={4: "x"})
    tok_no_eos.eos_token_id = None
    tok_no_eos.encode = lambda s, add_special_tokens=False: long_tokens
    ds_no_eos = ProbeTraceDataset([ex], tok_no_eos, max_cot_len=192)
    assert ds_no_eos[0][0] == long_tokens[:192]
