"""Offline tests for Phase 2 post-eval suite (probe, latent info, KV efficiency, aggregation)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from dlm.data.gsm8k_aug import GSM8KExample
from dlm.eval.eval_phase2_suite import (
    aggregate_plan_report,
    benchmark_bs1_latency,
    estimate_colar_tokens_seen,
    eval_colar_with_kv,
    evaluate_colar_probe_on_model,
    train_probe_for_scheme,
)
from dlm.models.phase2_colar import Phase2CoLaR


class _MockTok:
    def __init__(self):
        self.vocab = {"[PAD]": 0, "<eos>": 1, "###": 2, "<unk>": 3}
        self.pad_token = "[PAD]"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1
        self.unk_token_id = 3

    def __len__(self) -> int:
        return len(self.vocab)

    def _id(self, tok: str) -> int:
        if tok not in self.vocab:
            self.vocab[tok] = len(self.vocab)
        return self.vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False):
        tokens = []
        for part in text.replace("\n", " \n ").split(" "):
            if not part:
                continue
            if part in ("###", "\n"):
                tokens.append(self._id(part))
            else:
                for i in range(0, len(part), 2):
                    tokens.append(self._id(part[i : i + 2]))
        return tokens

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, self.unk_token_id)

    def __call__(self, texts, return_tensors="pt", add_special_tokens=False, padding=True, padding_side=None):
        side = padding_side or getattr(self, "padding_side", "left")
        encs = [self.encode(t) for t in texts]
        max_len = max(1, max(len(e) for e in encs))
        ids, masks = [], []
        for e in encs:
            p = max_len - len(e)
            if side == "left":
                ids.append([0] * p + e)
                masks.append([0] * p + [1] * len(e))
            else:
                ids.append(e + [0] * p)
                masks.append([1] * len(e) + [0] * p)
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv.get(int(t), "?") for t in ids if not (skip_special_tokens and int(t) in (0, 1)))

    def batch_decode(self, token_ids, skip_special_tokens=True):
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in token_ids]


class _MockLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=2,
            num_key_value_heads=2,
            num_attention_heads=4,
            head_dim=8,
            use_cache=False,
        )
        self.emb = torch.nn.Embedding(vocab_size, hidden_size)
        self.proj = torch.nn.Linear(hidden_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, inputs_embeds, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False, output_hidden_states=False, labels=None):
        h = torch.tanh(self.proj(inputs_embeds))
        logits = self.lm_head(h)
        cache = (torch.zeros(1),) if use_cache else None
        return SimpleNamespace(loss=None, logits=logits, hidden_states=(inputs_embeds, h) if output_hidden_states else None, past_key_values=cache)

    @torch.no_grad()
    def generate(self, inputs_embeds, attention_mask=None, max_new_tokens=6, **kwargs):
        cur = inputs_embeds
        out = []
        for _ in range(max_new_tokens):
            nxt = self.forward(cur).logits[:, -1, :].argmax(-1, keepdim=True)
            out.append(nxt)
            cur = torch.cat([cur, self.emb(nxt)], dim=1)
        return torch.cat(out, dim=1)


def _sample_examples():
    return [
        GSM8KExample(
            question="What is 2+3?",
            steps=["<<2+3=5>>"],
            answer="5",
            prompt="Q",
            target="T",
        ),
        GSM8KExample(
            question="Compute 4+6 and add 1?",
            steps=["<<4+6=10>>", "<<10+1=11>>"],
            answer="11",
            prompt="Q2",
            target="T2",
        ),
    ]


@pytest.mark.parametrize("system", ["colar", "colar_compute_aware", "colar_c1", "colar_c1_c2", "colar_c1_c3a"])
def test_latent_info_and_probe_decomposition(tmp_path, system: str):
    torch.manual_seed(0)
    tok = _MockTok()
    exs = _sample_examples()
    for ex in exs:
        tok.encode(f"Question: {ex.question} Let's think step by step:(Thinking speed: 3)Answer:{ex.answer}")
        for s in ex.steps:
            tok.encode(s)
    llm = _MockLM(vocab_size=max(128, len(tok.vocab) + 8), hidden_size=32)
    model = Phase2CoLaR(llm=llm, tokenizer=tok, system=system, c=3, c_prime=4, K=4, refine_steps=2, deterministic=True)

    p2, n2 = model.latent_generate([ex.question for ex in exs], max_n_latent_forward=3, max_new_tokens=4)
    p4, n4, lat4, kv4 = model.latent_generate([ex.question for ex in exs], max_n_latent_forward=3, max_new_tokens=4, return_latent_info=True)
    assert torch.equal(p2, p4)
    assert torch.equal(n2, n4)
    assert lat4.shape[0] == 2 and lat4.shape[2] == 32
    assert (kv4 > 0).all()

    probe_path = tmp_path / "probe.pt"
    probe = train_probe_for_scheme(model, exs, probe_path, probe_steps=3, batch_size=2, max_cot_len=32)
    assert probe_path.exists()
    res = evaluate_colar_probe_on_model(model, probe, exs, batch_size=2, max_cot_len=32)
    assert "reconstruction_ceiling" in res and "teacher_forced" in res and "free_running" in res
    assert "free_running_decodability" in res and "error_decomposition" in res
    assert "full_step_decodability" in res["free_running_decodability"]
    assert "problem_full_step_decodability" in res["free_running_decodability"]
    assert "problem_value_decodability" in res["free_running_decodability"]
    assert "valid_step_rate" in res["free_running_decodability"]

    kv_res = eval_colar_with_kv(model, exs, batch_size=2, max_n_latent_forward=3, max_new_tokens=4)
    assert kv_res["n_evaluated"] == 2 and kv_res["mean_kv_kb"] > 0

    bs1_res = benchmark_bs1_latency(model, exs, is_mtp=False)
    assert bs1_res["n_samples"] == 2 and bs1_res["ms_per_sample"] >= 0

    toks = estimate_colar_tokens_seen(exs, model, epochs=1, batch_size=2)
    assert toks > 0


def test_aggregate_plan_report(tmp_path):
    for s, acc in [(0, 0.14), (1, 0.15), (2, 0.16)]:
        d = tmp_path / f"full_p2a_colar_c1_c5_cp6_s{s}"
        d.mkdir()
        torch.save({"cfg": {"system": "colar_c1", "c": 5, "seed": s}}, d / "colar_final.pt")
        (d / "metrics_gsm8k.json").write_text(json.dumps({"answer_accuracy": acc, "mean_n_latent_forward": 6.0}))
        if s != 1:
            (d / "metrics_ood.json").write_text(
                json.dumps(
                    {
                        "svamp": {"answer_accuracy": 0.3},
                        "gsm_hard": {"answer_accuracy": 0.1},
                        "multiarith": {"answer_accuracy": 0.4},
                    }
                )
            )
    rep = aggregate_plan_report(tmp_path)
    assert "colar_c1" in rep and "15.00" in rep and "30.00%" in rep and "GSM-Hard=10.00%" in rep
    assert "1.00%" in rep  # ddof=1 sample std across (14, 15, 16)
    assert (tmp_path / "phase2_plan_audit_summary.json").exists()


def test_collect_snapshot_ckpts_and_skip_aggregate_on_run_dirs(tmp_path, monkeypatch):
    from dlm.eval import eval_phase2_suite as suite

    run_dir = tmp_path / "m3_colar7_10ep_s0"
    run_dir.mkdir()
    torch.save({"cfg": {"system": "colar", "c": 5, "seed": 0}, "step": 5023}, run_dir / "ckpt_step_5023.pt")
    torch.save({"cfg": {"system": "colar", "c": 5, "seed": 0}, "step": 10046}, run_dir / "ckpt_step_10046.pt")
    torch.save({"cfg": {"system": "colar", "c": 5, "seed": 0}, "step": 15070}, run_dir / "colar_final.pt")

    snaps = suite._collect_snapshot_ckpts(run_dir, "colar_final.pt")
    assert [s for s, _ in snaps] == [5023, 10046, 15070]
    assert suite._load_dir_cfg(run_dir)["c"] == 5

    agg_called = []
    monkeypatch.setattr(suite, "aggregate_plan_report", lambda root: agg_called.append(root) or "")
    monkeypatch.setattr(
        "sys.argv",
        ["eval_phase2_suite", "--outputs-root", str(tmp_path), "--run-dirs", str(run_dir), "--skip-snapshots", "--skip-probe", "--skip-efficiency"],
    )
    suite.main()
    assert agg_called == []


def test_probe_eval_slices_by_n_lat():
    tok = _MockTok()
    exs = _sample_examples()
    for ex in exs:
        tok.encode(f"Question: {ex.question} Let's think step by step:(Thinking speed: 3)Answer:{ex.answer}")
        for s in ex.steps:
            tok.encode(s)
    llm = _MockLM(vocab_size=max(128, len(tok.vocab) + 8), hidden_size=32)
    model = Phase2CoLaR(llm=llm, tokenizer=tok, system="colar", c=2, c_prime=2, deterministic=True)

    # Mock latent_generate so item 0 has 1 valid latent and item 1 has 0 valid latents,
    # while fr_comp is longer (length 4) with junk after valid length.
    def _fake_lat_gen(**kwargs):
        B = len(kwargs["questions"])
        n_lat = torch.tensor([1, 0][:B], dtype=torch.long)
        fr_comp = torch.ones((B, 4, 32))
        return torch.zeros((B, 1), dtype=torch.long), n_lat, fr_comp, torch.ones(B, dtype=torch.long)

    model.latent_generate = _fake_lat_gen

    seen_lens = []

    class _SpyProbe(torch.nn.Module):
        def forward(self, z_embeds, out_len):
            seen_lens.append((z_embeds.shape[0], z_embeds.shape[1]))
            return torch.zeros((z_embeds.shape[0], out_len, 128))

    res = evaluate_colar_probe_on_model(model, _SpyProbe(), exs, batch_size=2, max_cot_len=16)
    assert (1, 1) in seen_lens
    assert all(seq_len != 4 for b, seq_len in seen_lens if b == 1)
    assert res["free_running_decodability"]["n_pred_steps"] == 0


def test_eval_colar_dir_avoids_codec_nameerror(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import scripts.eval_m3_efficiency_ood as eff_ood

    run_dir = tmp_path / "m3_colar7_c5_s1"
    run_dir.mkdir()
    torch.save(
        {
            "cfg": {
                "system": "colar",
                "c": 5,
                "c_prime": 6,
                "K": 4,
                "refine_steps": 4,
                "dataset": "gsm8k",
            },
            "state_dict": {},
        },
        run_dir / "colar_final.pt",
    )

    tok = _MockTok()
    exs = _sample_examples()
    llm = _MockLM(vocab_size=max(128, len(tok.vocab) + 8), hidden_size=32)
    dummy_model = Phase2CoLaR(llm=llm, tokenizer=tok, system="colar", c=5, c_prime=6, deterministic=True)

    seen_max_fwd = []
    monkeypatch.setattr(eff_ood, "build_colar_model", lambda **kw: dummy_model)
    monkeypatch.setattr(eff_ood, "load_splits_for_dataset", lambda ds: {"test": exs})

    def _fake_bench(model, examples, is_mtp=False, max_n_latent_forward=64):
        seen_max_fwd.append(max_n_latent_forward)
        return {
            "n_samples": len(examples),
            "wall_clock_sec": 0.1,
            "ms_per_sample": 50.0,
            "mean_steps": 5.0,
            "mean_kv_tokens": 20.0,
            "mean_kv_kb": 640.0,
            "peak_vram_mb": 0.0,
        }

    monkeypatch.setattr(eff_ood, "benchmark_bs1_latency", _fake_bench)
    eff_ood.eval_colar_dir(run_dir, {}, torch.device("cpu"), torch.float32, model_name="dummy")
    assert seen_max_fwd == [64]
    assert (run_dir / "efficiency_bs1.json").exists()


def test_evaluate_generator_slices_to_valid_len():
    from dlm.train.train_llm_generator import evaluate_generator

    tok = _MockTok()
    ex1 = GSM8KExample(question="Q1", steps=["<<1+1=2>>"], answer="2", prompt="P1", target="<<1+1=2>> #### 2")
    ex2 = GSM8KExample(
        question="Q2",
        steps=["<<1+1=2>>", "<<2+2=4>>"],
        answer="4",
        prompt="P2",
        target="<<1+1=2>> <<2+2=4>> #### 4",
    )
    vocab_size = max(128, len(tok.vocab) + 16)
    bad_tok = tok._id("99999")
    good_tok = tok._id("2")

    class _FakeCfg:
        R = 1

    class _FakeCodec(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = _FakeCfg()

        def encode_standardized(self, cot_ids, cot_mask, q_ids=None, q_mask=None):
            return torch.zeros((cot_ids.shape[0], cot_ids.shape[1], 4))

        def unstandardize(self, z):
            return z

        def decode_logits(self, z, q_ids, q_mask, out_len):
            logits = torch.full((z.shape[0], out_len, vocab_size), -10.0)
            logits[:, :, good_tok] = 5.0
            logits[0, -1, bad_tok] = 10.0  # trailing padded position ignored only if sliced to valid_len
            return logits

    class _FakeGen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head_inner_steps = 1

        def teacher_forced_sample(self, q_ids, q_mask, gold_z):
            return gold_z

        def sample(self, q_ids, q_mask, n_latents):
            return torch.zeros((q_ids.shape[0], n_latents, 4))

    decoded_calls = []
    orig_decode = tok.decode

    def _spy_decode(ids, skip_special_tokens=True):
        decoded_calls.append(len(ids))
        assert int(bad_tok) not in [int(x) for x in ids]
        return orig_decode(ids, skip_special_tokens=skip_special_tokens)

    tok.decode = _spy_decode
    res = evaluate_generator(_FakeGen(), _FakeCodec(), tok, [ex1, ex2], torch.device("cpu"), batch_size=2, max_q_len=32, max_cot_len=64)
    assert res["free_running"]["n"] == 2
    assert len(set(decoded_calls)) == 2  # ex1 and ex2 sliced to different valid lengths

