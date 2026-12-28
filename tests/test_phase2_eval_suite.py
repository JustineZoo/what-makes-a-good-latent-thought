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


class _TensorBatch(dict):
    def to(self, device):
        return _TensorBatch({k: v.to(device) if torch.is_tensor(v) else v for k, v in self.items()})


class _MockTok:
    def __init__(self):
        self.vocab = {"[PAD]": 0, "<eos>": 1, "###": 2, "<unk>": 3}
        self.pad_token = "[PAD]"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1
        self.unk_token_id = 3
        self.padding_side = "left"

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
        return _TensorBatch({"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)})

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


def test_eval_m3_efficiency_logic_baseline_mtp_codi_and_baseline_maxlen(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import scripts.eval_m3_efficiency_ood as eff_ood
    from dlm.train.train_llm_baseline import build_argparser as baseline_argparser

    # ProsQA train goes up to 600 tokens; baseline SFT default max_len must not truncate at 512.
    assert baseline_argparser().parse_args(["--mode", "cot", "--out-dir", str(tmp_path)]).max_len >= 768

    tok = _MockTok()
    exs = _sample_examples()

    # 1. MTP on prosqa detects prosqa instead of querying GSM8K
    mtp_dir = tmp_path / "m3_prosqa_mtp_c5_15ep_s0"
    mtp_dir.mkdir()
    torch.save({"cfg": {"c": 5, "dataset": "prosqa", "mtp_hidden": 32}, "state_dict": {}}, mtp_dir / "mtp_final.pt")
    mtp_dummy = SimpleNamespace(
        llm=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2, hidden_size=32, num_attention_heads=4, head_dim=8)),
        load_state_dict=lambda sd, strict=False: None,
    )
    loaded_ds = []
    monkeypatch.setattr(eff_ood, "build_token_mtp_model", lambda **kw: mtp_dummy)
    monkeypatch.setattr(eff_ood, "load_splits_for_dataset", lambda ds: loaded_ds.append(ds) or {"test": exs})
    monkeypatch.setattr(
        eff_ood,
        "benchmark_bs1_latency",
        lambda model, examples, is_mtp=False, max_n_latent_forward=64: {
            "n_samples": len(examples),
            "wall_clock_sec": 0.1,
            "ms_per_sample": 50.0,
            "mean_steps": 5.0,
            "mean_kv_tokens": 20.0,
            "mean_kv_kb": 640.0,
            "peak_vram_mb": 0.0,
        },
    )
    eff_ood.eval_mtp_dir(mtp_dir, {}, torch.device("cpu"), torch.float32, model_name="dummy")
    assert loaded_ds == ["prosqa"]
    assert (mtp_dir / "efficiency_bs1.json").exists()

    # 2. CODI on prontoqa detects prontoqa and calls benchmark_codi_bs1_latency
    codi_dir = tmp_path / "m3_prontoqa_codi_faithful_k6_15ep_s0"
    codi_dir.mkdir()
    torch.save({"cfg": {"dataset": "prontoqa", "n_latents": 6, "recipe": "faithful"}, "state_dict": {}}, codi_dir / "codi_final.pt")
    codi_dummy = SimpleNamespace(load_state_dict=lambda sd, strict=False: None)
    monkeypatch.setattr(eff_ood, "build_codi_model", lambda **kw: codi_dummy)
    monkeypatch.setattr(
        eff_ood,
        "benchmark_codi_bs1_latency",
        lambda model, examples: {
            "n_samples": len(examples),
            "wall_clock_sec": 0.2,
            "ms_per_sample": 100.0,
            "mean_steps": 6.0,
            "mean_kv_tokens": 30.0,
            "mean_kv_kb": 960.0,
            "peak_vram_mb": 0.0,
        },
    )
    eff_ood.eval_codi_dir(codi_dir, {}, torch.device("cpu"), torch.float32, model_name="dummy")
    assert loaded_ds == ["prosqa", "prontoqa"]
    assert (codi_dir / "efficiency_bs1.json").exists()

    # 3. Baseline SFT on prosqa skips GSM8K math OOD and evaluates bs=1 on prosqa test split
    base_dir = tmp_path / "m3_prosqa_cot_15ep_s0"
    (base_dir / "ckpt_final").mkdir(parents=True)
    (base_dir / "metrics.json").write_text(json.dumps({"dataset": "prosqa", "mode": "cot"}))
    llm = _MockLM(vocab_size=max(128, len(tok.vocab) + 8), hidden_size=32)

    class _MockGenLM(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.config = inner.config
            self.inner = inner

        def eval(self):
            return self

        def to(self, dev):
            return self

        @torch.no_grad()
        def generate(self, input_ids=None, attention_mask=None, max_new_tokens=4, **kw):
            return torch.cat([input_ids, torch.ones((input_ids.shape[0], 2), dtype=torch.long)], dim=1)

    monkeypatch.setattr(eff_ood.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr(eff_ood.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: llm)
    monkeypatch.setattr(eff_ood.PeftModel, "from_pretrained", lambda b, p: _MockGenLM(b))
    eff_ood.eval_baseline_dir(base_dir, {}, {}, torch.device("cpu"), torch.float32, model_name="dummy")
    assert loaded_ds == ["prosqa", "prontoqa", "prosqa"]
    assert not (base_dir / "metrics_ood.json").exists()
    assert json.loads((base_dir / "efficiency_bs1.json").read_text())["dataset"] == "prosqa"

    # 4. TokenizedGSM8KDataset at default max_len=768 preserves full ProsQA >512-token target without truncating answer
    from dlm.train.train_llm_baseline import TokenizedGSM8KDataset
    from dlm.eval.gsm8k_metrics import score_prediction

    long_prompt = " ".join(f"w{i}" for i in range(300))
    long_ex = GSM8KExample(
        question=long_prompt,
        steps=["Sally is a scrompus.", "Every scrompus is a sterpus."],
        answer="Sally is a sterpus",
        prompt=long_prompt,
        target="Sally is a scrompus. Every scrompus is a sterpus.\n#### Sally is a sterpus",
    )
    tok_ds = TokenizedGSM8KDataset([long_ex], tok, max_len=baseline_argparser().parse_args(["--mode", "cot", "--out-dir", str(tmp_path)]).max_len)
    inp_ids, lbls = tok_ds[0]
    assert len(inp_ids) > 512 and lbls[-1] == tok.eos_token_id
    assert score_prediction(long_ex.target, long_ex.steps, long_ex.answer).answer_correct
    assert score_prediction("#### Sally is a sterpus", long_ex.steps, long_ex.answer).answer_correct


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


def test_eval_suite_probe_supports_colar_step_surprisal(tmp_path):
    from dlm.data.gsm8k_aug import format_prompt
    from dlm.data.surprisal_chunking import SurprisalChunkStore, make_example_cache_key, tokenize_steps_with_boundaries

    torch.manual_seed(0)
    tok = _MockTok()
    for s in ["Question:", "Let's", "think", "step", "by", "step:", "(Thinking", "speed:", "5)", "Answer:", "<<1+1=2>>", "<<2+2=4>>"]:
        tok.encode(s)
    exs = [
        GSM8KExample(question="1+1?", steps=["<<1+1=2>>"], answer="2", prompt=format_prompt("1+1?"), target=""),
        GSM8KExample(question="2+2?", steps=["<<1+1=2>>", "<<2+2=4>>"], answer="4", prompt=format_prompt("2+2?"), target=""),
    ]
    recs = []
    for ex in exs:
        c_ids, cuts, _, _ = tokenize_steps_with_boundaries(ex.steps, tok, max_cot_len=64, is_nl=False)
        recs.append({"key": make_example_cache_key(ex.prompt, ex.steps, is_nl=False), "c_ids": c_ids, "nlls": [1.0] * len(c_ids), "step_cuts": sorted(cuts)})
    store = SurprisalChunkStore.from_records(recs)

    lm = _MockLM(vocab_size=256, hidden_size=32)
    model = Phase2CoLaR(
        lm,
        tok,
        system="colar_step_surprisal",
        c=5,
        lp_intermediate_size=64,
        deterministic=True,
        surprisal_store=store,
        surprisal_tau=2.0,
        r_min=2,
        r_max=8,
        surprisal_is_nl=False,
    )
    probe_path = tmp_path / "probe_surp.pt"
    probe = train_probe_for_scheme(model, exs, probe_path, probe_steps=2, batch_size=2, max_cot_len=64)
    assert probe_path.exists()
    res = evaluate_colar_probe_on_model(model, probe, exs, batch_size=2, max_cot_len=64, max_n_latent_forward=4)
    assert "reconstruction_ceiling" in res and "free_running_decodability" in res


