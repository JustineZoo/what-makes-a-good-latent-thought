"""Offline unit tests verifying True Phase 2a CoLaR C1/C2/C3a/OOD invariants."""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dlm.models.phase2_colar import (
    FactorizedLatentPolicy,
    Phase2CoLaR,
    build_step_chunks,
    chunk_to_sub_slots,
    sqrt_mean_pool_chunk,
)


class _WordLevelMockTokenizer:
    """Minimal HuggingFace-compatible tokenizer for unit testing without network."""

    def __init__(self):
        self.vocab = {"[PAD]": 0, "<eos>": 1, "###": 2, "<unk>": 3}
        self.pad_token = "[PAD]"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1
        self.unk_token_id = 3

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
        encs = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
        max_len = max(1, max(len(e) for e in encs))
        ids, masks = [], []
        for e in encs:
            pad_n = max_len - len(e)
            if side == "left":
                ids.append([self.pad_token_id] * pad_n + e)
                masks.append([0] * pad_n + [1] * len(e))
            else:
                ids.append(e + [self.pad_token_id] * pad_n)
                masks.append([1] * len(e) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def batch_decode(self, token_ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        out = []
        for row in token_ids.tolist():
            pieces = []
            for tid in row:
                if skip_special_tokens and tid in (0, 1):
                    continue
                pieces.append(inv.get(tid, "?"))
            out.append("".join(pieces))
        return out


class _MockCausalLM(nn.Module):
    """Minimal causal LM honoring 2D or 4D additive attention masks."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, use_cache=False)
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.seen_generate_masks = []

    def get_input_embeddings(self):
        return self.emb

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        labels: torch.Tensor = None,
        past_key_values=None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ):
        B, L, H = inputs_embeds.shape
        q = self.q_proj(inputs_embeds)
        k_cur = self.k_proj(inputs_embeds)
        v_cur = self.v_proj(inputs_embeds)
        if past_key_values is not None and isinstance(past_key_values, tuple) and len(past_key_values) == 2:
            k = torch.cat([past_key_values[0], k_cur], dim=1)
            v = torch.cat([past_key_values[1], v_cur], dim=1)
        else:
            k, v = k_cur, v_cur
        Lk = k.shape[1]
        scores = torch.matmul(q, k.transpose(-1, -2)) / (H ** 0.5)

        if attention_mask is not None and attention_mask.dim() == 4:
            scores = scores + attention_mask.squeeze(1)
        else:
            if L > 1:
                causal = torch.triu(torch.ones((L, Lk), device=inputs_embeds.device, dtype=torch.bool), diagonal=Lk - L + 1)
                scores = scores.masked_fill(causal.unsqueeze(0), -1e4)
            if attention_mask is not None and attention_mask.dim() == 2 and attention_mask.shape[1] == Lk:
                pad_k = (attention_mask == 0).unsqueeze(1).expand(B, L, Lk)
                if L == Lk:
                    diag = torch.eye(L, device=inputs_embeds.device, dtype=torch.bool).unsqueeze(0)
                    pad_k = pad_k & ~diag
                scores = scores.masked_fill(pad_k, -1e4)

        attn = torch.softmax(scores, dim=-1)
        h = torch.tanh(self.out_proj(torch.matmul(attn, v)) + inputs_embeds)
        logits = self.lm_head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        new_cache = (k, v) if use_cache else None
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=(inputs_embeds, h) if output_hidden_states else None,
            past_key_values=new_cache,
        )

    @torch.no_grad()
    def generate(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor = None, max_new_tokens: int = 8, **kwargs):
        if attention_mask is not None:
            self.seen_generate_masks.append(attention_mask.detach().cpu().clone())
        cur_emb = inputs_embeds
        cur_mask = attention_mask
        gen = []
        for _ in range(max_new_tokens):
            out = self.forward(cur_emb, attention_mask=cur_mask)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen.append(nxt)
            cur_emb = torch.cat([cur_emb, self.emb(nxt)], dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat([cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=cur_mask.device)], dim=1)
        return torch.cat(gen, dim=1)


def test_c1_step_alignment_and_no_boundary_crossing():
    tok = _WordLevelMockTokenizer()
    sep_id = tok.convert_tokens_to_ids("###")
    step1 = "<<12+34=46>>"
    step2 = "<<46*2=92>>"
    steps_str = f"{step1}\n{step2}"

    chunks = build_step_chunks(steps_str, tok, sep_id, use_c1=True, c=5, c_prime=10)
    assert chunks[0] == [sep_id], "Chunk 0 must be '###' separator"
    assert len(chunks) >= 3
    assert chunks[1] == tok.encode(step1)
    assert chunks[2] == tok.encode(step2)

    fixed = build_step_chunks(steps_str, tok, sep_id, use_c1=False, c=4)
    assert any(len(ch) == 4 for ch in fixed[1:])


def test_c2_sub_slot_exact_algebraic_reconstruction_for_all_n():
    torch.manual_seed(0)
    H, K = 32, 4
    policy = FactorizedLatentPolicy(feature_size=H, n_slots=K, intermediate_size=64)

    # Verify exact algebraic equality for ALL chunk lengths N >= 1 (including indivisible 3, 5, 6, 7, 9)
    for n_tokens in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12]:
        tok_embeds = torch.randn(n_tokens, H)
        full_chunk = sqrt_mean_pool_chunk(tok_embeds)
        sub_slots = chunk_to_sub_slots(tok_embeds, K=K)
        assert sub_slots.shape == (K, H)
        combined = policy.combine_slots(sub_slots.unsqueeze(0)).squeeze(0)
        assert torch.allclose(combined, full_chunk, atol=1e-4), f"Failed exact identity at N={n_tokens}"


def test_c3a_mask_has_zero_future_leakage():
    torch.manual_seed(0)
    tok = _WordLevelMockTokenizer()
    for s in ["Question:", "Let's", "think", "step", "by", "step:", "(Thinking", "speed:", "5)", "Answer:", "<<1+1=2>>", "<<2+2=4>>", "<<4+4=8>>", "8"]:
        tok.encode(s)

    llm = _MockCausalLM(vocab_size=256, hidden_size=32)
    model = Phase2CoLaR(llm=llm, tokenizer=tok, system="colar_c1_c3a", c=5, c_prime=6, K=4, refine_steps=4, lp_intermediate_size=64)
    model.eval()

    q_mask = torch.tensor([[0, 1, 1]])
    steps_mask = torch.tensor([[1, 1, 1, 1]])  # ###, chunk1, chunk2, chunk3
    a_mask = torch.tensor([[1, 1, 1]])
    attn_4d = model._build_c3a_train_mask(q_mask, steps_mask, a_mask, dtype=torch.float32)

    L_q, L_s = q_mask.shape[1], steps_mask.shape[1]
    L_qs = L_q + L_s
    # Query t=0 sits at index L_qs + 0 and predicts CleanStep 1 (col L_q + 1); must NOT attend to col >= L_q + 1 in clean steps!
    q0_row = attn_4d[0, 0, L_qs + 0]
    assert q0_row[0].item() < -1e3  # pad q_mask=0 masked
    assert q0_row[1].item() == 0.0 and q0_row[L_q].item() == 0.0  # Q and CleanStep 0 ('###') allowed
    assert q0_row[L_q + 1].item() < -1e3  # target CleanStep 1 strictly masked
    assert q0_row[L_q + 2].item() < -1e3  # future CleanStep 2 strictly masked
    assert q0_row[L_qs + 0].item() == 0.0  # self query allowed

    # Numerical non-leakage check: perturbing future CleanStep 2 embedding must leave Query 0 hidden output unchanged
    x = torch.randn(1, attn_4d.shape[-1], 32)
    x2 = x.clone()
    x2[0, L_q + 2] += 100.0
    h1 = llm(inputs_embeds=x, attention_mask=attn_4d, output_hidden_states=True).hidden_states[-1][0, L_qs + 0]
    h2 = llm(inputs_embeds=x2, attention_mask=attn_4d, output_hidden_states=True).hidden_states[-1][0, L_qs + 0]
    assert torch.allclose(h1, h2, atol=1e-5)


@pytest.mark.parametrize(
    "system",
    ["colar", "colar_c1", "colar_c2", "colar_c1_c2", "colar_c3a", "colar_c1_c3a", "colar_c2_c3a", "colar_c1_c2_c3a"],
)
def test_phase2_colar_end_to_end_forward_backward_and_ood_rollout(system: str):
    torch.manual_seed(42)
    tok = _WordLevelMockTokenizer()
    for s in ["Question:", "Let's", "think", "step", "by", "step:", "(Thinking", "speed:", "5)", "Answer:", "<<5+3=8>>", "<<8*2=16>>", "16", "42"]:
        tok.encode(s)

    llm = _MockCausalLM(vocab_size=256, hidden_size=32)
    model = Phase2CoLaR(llm=llm, tokenizer=tok, system=system, c=5, c_prime=6, K=4, refine_steps=2, lp_intermediate_size=64)

    questions = ["Tom has 5 apples and buys 3.", "Another problem with two steps."]
    steps = ["<<5+3=8>>\n<<8*2=16>>", "<<10+32=42>>"]
    answers = ["16", "42"]

    loss_dict = model(questions, steps, answers, rng=random.Random(0))
    assert torch.isfinite(loss_dict["total_loss"])
    loss_dict["total_loss"].backward()

    llm_grad = sum(p.grad.abs().sum().item() for p in model.llm.parameters() if p.grad is not None)
    lp_grad = sum(p.grad.abs().sum().item() for p in model.latent_policy.parameters() if p.grad is not None)
    assert llm_grad > 0.0
    assert lp_grad > 0.0

    ood_loss = model(["OOD question?"], [""], ["99"], rng=random.Random(0))
    assert torch.isfinite(ood_loss["total_loss"])

    pred_ids, n_lat = model.latent_generate(["OOD question?"], max_n_latent_forward=5, max_new_tokens=6)
    assert pred_ids.shape == (1, 6)
    assert n_lat.shape == (1, 1)
    assert 1 <= n_lat.item() <= 5


def test_identical_tokens_matches_c1_flat_ids():
    from dlm.models.phase2_colar import build_step_chunks

    tok = _WordLevelMockTokenizer()
    sep_id = tok.convert_tokens_to_ids("###")
    steps_str = "<<5+3=8>>\n<<8*2=16>>\n<<16+1=17>>"
    ch_fixed = build_step_chunks(steps_str, tok, sep_id, use_c1=False, c=2, identical_tokens=True)
    ch_c1 = build_step_chunks(steps_str, tok, sep_id, use_c1=True, c=2, c_prime=2, merge_whole_steps=True)
    flat_fixed = [tid for c in ch_fixed[1:] for tid in c]
    flat_c1 = [tid for c in ch_c1[1:] for tid in c]
    assert flat_fixed == flat_c1


def test_colar_compute_aware_matches_route_b_boundaries_and_trains():
    from dlm.data.chunking import build_codec_chunks
    from dlm.models.phase2_colar import Phase2CoLaR, build_step_chunks

    tok = _WordLevelMockTokenizer()
    for s in ["Question:", "Let's", "think", "step", "by", "step:", "(Thinking", "speed:", "5)", "Answer:", "<<5+3=8>>", "<<8*2=16>>", "16"]:
        tok.encode(s)

    sep_id = tok.convert_tokens_to_ids("###")
    steps = ["<<5+3=8>>", "<<8*2=16>>"]
    ch_colar = build_step_chunks("\n".join(steps), tok, sep_id, chunk_strategy="compute_aware", c_expr=12, c_res=4)
    ch_rb = build_codec_chunks(steps, tok, strategy="compute_aware", c_expr=12, c_res=4)
    assert ch_colar[0] == [sep_id]
    assert ch_colar[1:] == ch_rb

    llm = _MockCausalLM(vocab_size=256, hidden_size=32)
    model = Phase2CoLaR(llm=llm, tokenizer=tok, system="colar_compute_aware", c=5, lp_intermediate_size=64)
    assert model.chunk_strategy == "compute_aware"
    out = model(["Tom has 5 apples."], ["\n".join(steps)], ["16"], rng=random.Random(0))
    assert torch.isfinite(out["total_loss"])
    out["total_loss"].backward()


@pytest.mark.parametrize("system", ["colar_compute_aware", "colar_c1_c3a"])
def test_phase2_colar_batched_vs_bs1_and_contiguous_mask(system: str):
    torch.manual_seed(7)
    tok = _WordLevelMockTokenizer()
    for s in ["Question:", "Let's", "think", "step", "by", "step:", "(Thinking", "speed:", "3)", "Short", "Much", "longer", "multi", "word", "query?"]:
        tok.encode(s)
    llm = _MockCausalLM(vocab_size=256, hidden_size=32)
    model = Phase2CoLaR(llm=llm, tokenizer=tok, system=system, c=3, c_prime=4, K=4, refine_steps=2, deterministic=True).eval()

    qs = ["Short?", "Much longer multi word math query?"]
    llm.seen_generate_masks.clear()
    pred_b, nlat_b, lat_b, kv_b = model.latent_generate(qs, max_n_latent_forward=3, max_new_tokens=4, return_latent_info=True)

    # Every row in the mask passed to llm.generate must be strictly left-padded [0..0, 1..1] with NO interior 0s.
    gen_mask = llm.seen_generate_masks[-1]
    for row in gen_mask.tolist():
        seen_one = False
        for v in row:
            if v == 1:
                seen_one = True
            else:
                assert not seen_one, f"Interior zero found in generate attention_mask: {row}"

    p0, n0, l0, kv0 = model.latent_generate([qs[0]], max_n_latent_forward=3, max_new_tokens=4, return_latent_info=True)
    p1, n1, l1, kv1 = model.latent_generate([qs[1]], max_n_latent_forward=3, max_new_tokens=4, return_latent_info=True)
    assert torch.equal(pred_b[0:1], p0) and torch.equal(pred_b[1:2], p1)
    assert torch.equal(nlat_b[0:1], n0) and torch.equal(nlat_b[1:2], n1)
    assert torch.equal(kv_b[0:1], kv0) and torch.equal(kv_b[1:2], kv1)
    assert torch.allclose(lat_b[0, : int(n0.item())], l0[0, : int(n0.item())], atol=1e-5)
    assert torch.allclose(lat_b[1, : int(n1.item())], l1[0, : int(n1.item())], atol=1e-5)


@pytest.mark.parametrize("is_nl", [False, True])
def test_colar_step_surprisal_meanpool_and_batched_parity(tmp_path, is_nl: bool):
    from dlm.data.gsm8k_aug import GSM8KExample, format_prompt
    from dlm.data.surprisal_chunking import (
        SurprisalChunkStore,
        make_example_cache_key,
        surprisal_cache_filename,
        tokenize_steps_with_boundaries,
    )
    from dlm.train.train_phase2_colar import load_surprisal_for_colar

    torch.manual_seed(11)
    tok = _WordLevelMockTokenizer()
    tok.decode = lambda ids, skip_special_tokens=True: tok.batch_decode(torch.tensor([ids]), skip_special_tokens=skip_special_tokens)[0]
    for s in [
        "Question:", "Let's", "think", "step", "by", "step:", "(Thinking", "speed:", "5)",
        "Answer:", "Short?", "Longer", "prose", "math", "query?", "16", "24",
        "<<5+3=8>>", "<<8*2=16>>", "<<16+4=20>>", "<<20/2=10>>", "First", "she", "adds", "5+3=8.", "Then", "8*2=16.",
    ]:
        tok.encode(s)

    exs = [
        GSM8KExample(
            question="Short?",
            steps=(
                ["First she adds 5+3=8.", "Then 8*2=16."]
                if is_nl
                else ["<<5+3=8>>", "<<8*2=16>>", "<<16+4=20>>", "<<20/2=10>>"]
            ),
            answer="10",
            prompt=format_prompt("Short?"),
            target="",
        ),
        GSM8KExample(
            question="Longer prose math query?",
            steps=(
                ["First 3*8=24.", "Done."]
                if is_nl
                else ["<<3*8=24>>", "<<24+1=25>>", "<<25-5=20>>", "<<20+4=24>>"]
            ),
            answer="24",
            prompt=format_prompt("Longer prose math query?"),
            target="",
        ),
    ]

    records = []
    for ex in exs:
        c_ids, cuts, _, _ = tokenize_steps_with_boundaries(ex.steps, tok, max_cot_len=160, is_nl=is_nl)
        nlls = [1.2] * len(c_ids)
        records.append({
            "key": make_example_cache_key(ex.prompt, ex.steps, is_nl=is_nl),
            "c_ids": c_ids,
            "nlls": nlls,
            "step_cuts": sorted(cuts),
        })

    ds_name = "gsm8k_nl" if is_nl else "gsm8k"
    ds_tag = "gsm8k_nl" if is_nl else "gsm8k"
    max_cot = 512 if is_nl else 160
    store = SurprisalChunkStore.from_records(records)
    for sp in ("train", "validation", "test"):
        store.save(tmp_path / surprisal_cache_filename(ds_tag, sp, max_cot, is_nl))
    if is_nl:
        import json
        (tmp_path / "calibration_summary.json").write_text(
            json.dumps({"gsm8k": {"step_aligned_surprisal": {"tau": 2.4}}})
        )

    loaded_store, tau, loaded_is_nl = load_surprisal_for_colar(
        dataset=ds_name,
        cache_dir=tmp_path,
        max_cot_len=max_cot,
        surprisal_tau=(2.4 if is_nl else 0.0),
        r_min=2,
        r_max=8,
    )
    assert loaded_is_nl is is_nl
    assert tau > 0.0

    llm = _MockCausalLM(vocab_size=256, hidden_size=32)
    model = Phase2CoLaR(
        llm=llm,
        tokenizer=tok,
        system="colar_step_surprisal",
        c=5,
        lp_intermediate_size=64,
        deterministic=True,
        max_cot_len=max_cot,
        surprisal_store=loaded_store,
        surprisal_tau=tau,
        r_min=2,
        r_max=8,
        surprisal_is_nl=loaded_is_nl,
    )
    assert model.chunk_strategy == "step_aligned_surprisal"

    # Verify exact chunk boundary & sqrt-mean-pooling parity against SurprisalChunkStore
    steps_strs = ["\n".join(ex.steps) for ex in exs]
    batch_chunks = model.build_chunks_for_batch(
        steps_strs,
        questions=[ex.question for ex in exs],
        prompts=[ex.prompt for ex in exs],
        step_lists=[ex.steps for ex in exs],
    )
    for b, ex in enumerate(exs):
        expected_chunks = loaded_store.get_chunks(
            ex.prompt, ex.steps, strategy="step_aligned_surprisal", tau=tau, r_min=2, r_max=8, is_nl=is_nl
        )
        assert batch_chunks[b][0] == [model.thinking_separator_id]
        assert batch_chunks[b][1:] == expected_chunks

    sep_emb = model.get_input_embeddings()(torch.tensor([[model.thinking_separator_id]]))
    steps_embeds, steps_mask, _, _ = model.compress_steps_batch(
        steps_strs,
        answer_sep_embed=sep_emb.expand(len(exs), 1, -1),
        questions=[ex.question for ex in exs],
        prompts=[ex.prompt for ex in exs],
        step_lists=[ex.steps for ex in exs],
    )
    # Check sqrt_mean_pool_chunk matches first real chunk of example 0
    v0 = (steps_mask[0] == 1).nonzero(as_tuple=True)[0]
    first_chunk_ids = torch.tensor(batch_chunks[0][1], dtype=torch.long)
    expected_pool = sqrt_mean_pool_chunk(model.get_input_embeddings()(first_chunk_ids))
    assert torch.allclose(steps_embeds[0, v0[1]], expected_pool, atol=1e-6)

    # Forward + backward
    out = model(
        [ex.question for ex in exs],
        steps_strs,
        [ex.answer for ex in exs],
        rng=random.Random(0),
        prompts=[ex.prompt for ex in exs],
        step_lists=[ex.steps for ex in exs],
    )
    assert torch.isfinite(out["total_loss"])
    out["total_loss"].backward()
    assert sum(p.grad.abs().sum().item() for p in model.latent_policy.parameters() if p.grad is not None) > 0.0

    # Batched vs bs=1 generation parity
    model.eval()
    qs = [ex.question for ex in exs]
    pred_b, nlat_b, lat_b, kv_b = model.latent_generate(qs, max_n_latent_forward=4, max_new_tokens=4, return_latent_info=True)
    p0, n0, l0, kv0 = model.latent_generate([qs[0]], max_n_latent_forward=4, max_new_tokens=4, return_latent_info=True)
    p1, n1, l1, kv1 = model.latent_generate([qs[1]], max_n_latent_forward=4, max_new_tokens=4, return_latent_info=True)
    assert torch.equal(pred_b[0:1], p0) and torch.equal(pred_b[1:2], p1)
    assert torch.equal(nlat_b[0:1], n0) and torch.equal(nlat_b[1:2], n1)
    assert torch.equal(kv_b[0:1], kv0) and torch.equal(kv_b[1:2], kv1)
    assert torch.allclose(lat_b[0, : int(n0.item())], l0[0, : int(n0.item())], atol=1e-5)
    assert torch.allclose(lat_b[1, : int(n1.item())], l1[0, : int(n1.item())], atol=1e-5)


def test_train_phase2_colar_gsm8k_nl_requires_large_max_cot_len(monkeypatch):
    import sys
    from dlm.train.train_phase2_colar import main as colar_main

    monkeypatch.setattr(sys, "argv", ["train_phase2_colar.py", "--system", "colar", "--dataset", "gsm8k_nl", "--max-cot-len", "160"])
    with pytest.raises(ValueError, match="gsm8k_nl has traces"):
        colar_main()


