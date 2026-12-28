"""Offline tests for M3 CODI self-distillation reproduction."""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.models.codi import CODI
from dlm.train.train_codi import _compute_lr


class _Tok:
    def __init__(self):
        self.vocab = {"[PAD]": 0, "<eos>": 1}
        self.pad_token = "[PAD]"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False):
        out = []
        for ch in text.split(" "):
            if not ch:
                continue
            for piece in [ch[i : i + 2] for i in range(0, len(ch), 2)]:
                if piece not in self.vocab:
                    self.vocab[piece] = len(self.vocab)
                out.append(self.vocab[piece])
        return out

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv.get(int(t), "?") for t in ids if not (skip_special_tokens and int(t) in (0, 1)))

    def batch_decode(self, ids, skip_special_tokens=True):
        return [self.decode(r, skip_special_tokens=skip_special_tokens) for r in ids]


class _MiniLlama(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=2,
            num_key_value_heads=2,
            num_attention_heads=4,
            head_dim=8,
            use_cache=False,
        )
        self.is_gradient_checkpointing = False
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        labels=None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ):
        x0 = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        if past_key_values is not None:
            hist = torch.cat([past_key_values, x0], dim=1)
        else:
            hist = x0
        B, L_q, H = x0.shape
        L_k = hist.shape[1]
        q = self.q_proj(x0)
        k = self.k_proj(hist)
        v = self.v_proj(hist)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (H ** 0.5)
        offset = L_k - L_q
        q_pos = torch.arange(offset, offset + L_q, device=x0.device)[:, None]
        k_pos = torch.arange(L_k, device=x0.device)[None, :]
        causal = k_pos > q_pos
        scores = scores.masked_fill(causal.unsqueeze(0), -1e4)
        if attention_mask is not None:
            key_pad = (attention_mask[:, -L_k:] == 0).unsqueeze(1).expand(B, L_q, L_k)
            key_pad = key_pad & ~causal.unsqueeze(0)
            scores = scores.masked_fill(key_pad, -1e4)
        h1 = x0 + torch.matmul(torch.softmax(scores, dim=-1), v)
        h2 = h1 + self.mlp(h1)
        logits = self.lm_head(h2)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=(x0, h1, h2) if output_hidden_states else None,
            past_key_values=hist if use_cache else None,
        )


def test_codi_forward_backward_cache_equivalence_and_generate():
    torch.manual_seed(0)
    tok = _Tok()
    llm = _MiniLlama(vocab_size=256, hidden_size=32)
    model = CODI(llm=llm, tokenizer=tok, n_latents=6, kd_weight=20.0)

    questions = ["A short question here?", "A much longer second math question with extra words?"]
    steps = ["<<2+3=5>>", "<<4*5=20>>\n<<20+1=21>>"]
    answers = ["5", "21"]

    # 1. Teacher input must have zero middle PAD tokens before prefix/answer
    q_ids_list = [tok.encode(model.question_template.format(q)) for q in questions]
    t_ids, t_mask, _, t_lbl, t_idx = model._build_teacher_inputs(q_ids_list, steps, answers, device=torch.device("cpu"))
    for b in range(len(questions)):
        valid = t_mask[b].sum().item()
        assert (t_mask[b, :valid] == 1).all() and (t_mask[b, valid:] == 0).all()
        assert t_ids[b, t_idx[b]].item() == model.prefix_ids[-1]
        assert (t_lbl[b, valid:] == -100).all()

    # 2. Cached vs uncached (gradient-checkpointing fallback) student losses match closely
    model.eval()
    with torch.no_grad():
        llm.is_gradient_checkpointing = False
        out_cached = model(questions, steps, answers)
        llm.is_gradient_checkpointing = True
        out_nocache = model(questions, steps, answers)
    assert torch.allclose(out_cached["total_loss"], out_nocache["total_loss"], atol=1e-4)

    # 3. Full backward populates LoRA/LLM, projector, and <bot>/<eot> gradients
    llm.is_gradient_checkpointing = False
    model.train()
    loss_dict = model(questions, steps, answers)
    assert torch.isfinite(loss_dict["total_loss"])
    loss_dict["total_loss"].backward()
    assert model.bot_embed.grad.abs().sum().item() > 0.0
    assert model.eot_embed.grad.abs().sum().item() > 0.0
    assert sum(p.grad.abs().sum().item() for p in model.prj.parameters() if p.grad is not None) > 0.0
    assert sum(p.grad.abs().sum().item() for p in model.llm.parameters() if p.grad is not None) > 0.0

    # 4. Rollout emits fixed n_latents=6 and pre-answer KV length (independent of max_new_tokens)
    pred_ids, n_lat, kv_len = model.eval().codi_generate(questions, max_new_tokens=6)
    _, _, kv_len_short = model.eval().codi_generate(questions, max_new_tokens=2)
    assert pred_ids.shape == (2, 6)
    assert (n_lat == 6).all()
    assert (kv_len > 6).all()
    assert torch.equal(kv_len, kv_len_short)

    # 5. Cosine + warmup LR schedule endpoints
    assert _compute_lr(0, 100, 8e-4, 0.03, True) < 8e-4
    assert abs(_compute_lr(2, 100, 8e-4, 0.03, True) - 8e-4) < 1e-8
    assert _compute_lr(100, 100, 8e-4, 0.03, True) < 1e-8


def test_codi_extract_latents_and_unified_probe(tmp_path):
    from dlm.data.gsm8k_aug import GSM8KExample
    from dlm.eval.eval_codi_probe import evaluate_codi_probe, train_codi_probe

    torch.manual_seed(0)
    tok = _Tok()
    exs = [
        GSM8KExample(question="What is 2+3?", steps=["<<2+3=5>>"], answer="5", prompt="Q1", target="T1"),
        GSM8KExample(question="What is 4+5?", steps=["<<4+5=9>>"], answer="9", prompt="Q2", target="T2"),
    ]
    for ex in exs:
        tok.encode(f"Question: {ex.question} Solution: The answer is: {ex.answer}")
        for s in ex.steps:
            tok.encode(s)

    model = CODI(llm=_MiniLlama(vocab_size=256, hidden_size=32), tokenizer=tok, n_latents=6, kd_weight=20.0).eval()
    latents = model.extract_student_latents([ex.question for ex in exs])
    assert latents.shape == (2, 6, 32)

    probe_path = tmp_path / "codi_probe_4l.pt"
    probe = train_codi_probe(model, exs, probe_path, probe_steps=2, batch_size=2, max_cot_len=32)
    assert probe_path.exists()
    res = evaluate_codi_probe(model, probe, exs, batch_size=2, max_cot_len=32)
    assert res["n_latents"] == 6
    assert "free_running" in res and "free_running_decodability" in res
    assert "problem_full_step_decodability" in res["free_running_decodability"]
    assert "full_step_decodability" in res["free_running_decodability"]
    assert "valid_step_rate" in res["free_running_decodability"]


class _LlamaLikeTok:
    """Mimics Llama-3.2 BPE behavior: BOS=128000->2, EOS=3, ' 42'->[' ','42'], ' True'->[' True']."""

    def __init__(self):
        self.vocab = {"[PAD]": 0, "<eos>": 1, "<bos>": 2, " ": 3, "42": 4, " True": 5, " False": 6, "The": 7, " answer": 8, " is": 9, ":": 10, "\n": 11, "-3": 12}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2

    def _add(self, tok: str) -> int:
        if tok not in self.vocab:
            self.vocab[tok] = len(self.vocab)
        return self.vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False):
        ids = [self.bos_token_id] if add_special_tokens else []
        if text == "The answer is:":
            return ids + [7, 8, 9, 10]
        if text == " 42":
            return ids + [3, 4]
        if text == " True":
            return ids + [5]
        if text == " False":
            return ids + [6]
        if text == " -3":
            return ids + [12]
        for piece in text.replace("\n", " \n ").split(" "):
            if piece:
                ids.append(self._add(piece))
        return ids

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        out = []
        for t in ids:
            ti = int(t)
            if skip_special_tokens and ti in (0, 1, 2):
                continue
            out.append(inv.get(ti, "?"))
        return "".join(out)

    def batch_decode(self, ids, skip_special_tokens=True):
        return [self.decode(r, skip_special_tokens=skip_special_tokens) for r in ids]


def test_codi_faithful_recipe_matches_paper_and_official_git():
    from dlm.train.train_codi import (
        _resolve_train_defaults,
        build_argparser,
        codi_build_kwargs_from_cfg,
        extract_codi_pred_answer,
        filter_codi_train_examples,
    )

    torch.manual_seed(1)
    tok = _LlamaLikeTok()
    orig_vocab = 64
    llm = _MiniLlama(vocab_size=orig_vocab + 3, hidden_size=32)
    with torch.no_grad():
        llm.emb.weight[orig_vocab + 1].fill_(0.25)
        llm.emb.weight[orig_vocab + 2].fill_(-0.5)

    model = CODI(
        llm=llm,
        tokenizer=tok,
        n_latents=6,
        kd_weight=20.0,
        recipe="faithful",
        use_newline_delims=True,
        orig_vocab_size=orig_vocab,
        pad_token_id=orig_vocab,
    )
    # 1. Frozen special embeddings initialized from resized vocab rows (orig+1, orig+2)
    assert not model.bot_embed.requires_grad and not model.eot_embed.requires_grad
    assert torch.allclose(model.bot_embed, torch.full((1, 1, 32), 0.25))
    assert torch.allclose(model.eot_embed, torch.full((1, 1, 32), -0.5))
    assert model._pad_id() == orig_vocab

    # 2. BOS prepended to Q; last CoT step dropped; newline delimiters; exact distill positions
    questions = ["Q1", "Q2 longer"]
    steps = ["step1\nstep2\nLAST_STEP", "a1\nLAST_A"]
    answers = ["42", "True"]
    q_ids = [model._encode_question(q) for q in questions]
    assert all(q[0] == tok.bos_token_id for q in q_ids)
    assert q_ids[0][-1] == tok.vocab["\n"]

    # Pre-register sentinel tokens so checking absence truly tests dropping last CoT step.
    last_step_id = tok._add("LAST_STEP")
    last_a_id = tok._add("LAST_A")
    t_ids, t_mask, _, t_lbl, t_idx = model._build_teacher_inputs(q_ids, steps, answers, torch.device("cpu"))
    assert last_step_id not in t_ids[0].tolist()
    assert last_a_id not in t_ids[1].tolist()
    assert tok.vocab["step2"] in t_ids[0].tolist()
    # Numeric ' 42' -> distills ' ' (predicts '42'); boolean ' True' -> distills ':' (predicts ' True')
    assert t_ids[0, t_idx[0]].item() == tok.vocab[" "] and t_ids[0, t_idx[0] + 1].item() == tok.vocab["42"]
    assert t_ids[1, t_idx[1]].item() == tok.vocab[":"] and t_ids[1, t_idx[1] + 1].item() == tok.vocab[" True"]
    # Prefix/answer unmasked in teacher labels; Q masked
    assert (t_lbl[0, : len(q_ids[0])] == -100).all()
    assert (t_lbl[0, t_idx[0] : t_idx[0] + 2] == t_ids[0, t_idx[0] : t_idx[0] + 2]).all()

    # Student distill offsets align identically with teacher targets
    a_ids, _, a_lbl, s_off = model._build_student_answer_inputs(answers, torch.device("cpu"))
    assert s_off[0] == len(model.prefix_ids) + 1  # ' ' inside [<eot>, *prefix, ' ', '42', eos]
    assert s_off[1] == len(model.prefix_ids)  # ':' inside [<eot>, *prefix, ' True', eos]
    assert (a_lbl[0, : len(model.prefix_ids)] == torch.tensor(model.prefix_ids)).all()

    # 3. Per-layer teacher-std KD over all hidden states (incl. layer 0) matches reference formula
    s_fake = torch.randn(2, 3, 32)
    t_fake = torch.stack([torch.randn(2, 32) * 0.1, torch.randn(2, 32) * 1.0, torch.randn(2, 32) * 10.0], dim=1)
    got = model._compute_kd_loss(s_fake, t_fake)
    ref = sum(F.smooth_l1_loss(s_fake[:, j], t_fake[:, j]) / t_fake[:, j].std() for j in range(3)) / 3.0
    assert torch.allclose(got, ref, atol=1e-6)

    # 4. Cached vs uncached equivalence under faithful mode + backward leaves bot/eot grads None
    model.eval()
    with torch.no_grad():
        llm.is_gradient_checkpointing = False
        out_c = model(questions, steps, answers)
        llm.is_gradient_checkpointing = True
        out_u = model(questions, steps, answers)
    assert torch.allclose(out_c["total_loss"], out_u["total_loss"], atol=1e-4)

    llm.is_gradient_checkpointing = False
    model.train()
    loss_d = model(questions, steps, answers)
    loss_d["total_loss"].backward()
    assert model.bot_embed.grad is None and model.eot_embed.grad is None
    assert sum(p.grad.abs().sum().item() for p in model.prj.parameters() if p.grad is not None) > 0.0

    # 5. generate_from_eot slices dummy resized vocab tokens (>= orig_vocab_size)
    llm.lm_head = nn.Linear(32, orig_vocab + 3, bias=True)
    with torch.no_grad():
        llm.lm_head.weight.zero_()
        llm.lm_head.bias.zero_()
        llm.lm_head.bias[orig_vocab + 1] = 10.0  # dummy <bot> would win without slicing
        llm.lm_head.bias[tok.vocab["42"]] = 5.0
    pred_ids, n_lat, kv_len = model.eval().codi_generate(questions, max_new_tokens=4)
    assert (pred_ids < orig_vocab).all()
    assert (pred_ids == tok.vocab["42"]).all()
    assert (n_lat == 6).all()
    assert kv_len.shape == (2,)

    v2 = CODI(llm=llm, tokenizer=tok, recipe="faithful", protocol="v2",
              orig_vocab_size=orig_vocab, pad_token_id=orig_vocab)
    assert v2.decode_budget == 256 and v2.decode_vocab_limit == orig_vocab + 2
    v2_ids, _, _ = v2.eval().codi_generate(questions, max_new_tokens=2)
    assert (v2_ids == orig_vocab + 1).all()
    assert torch.isfinite(v2.train()(questions, steps, answers)["total_loss"])
    assert model.decode_budget == 32

    # 6. Parser handles official 'The answer is:' plus legacy fallbacks
    assert extract_codi_pred_answer("The answer is: 42") == "42"
    assert extract_codi_pred_answer("The answer is: True") == "True"
    assert extract_codi_pred_answer("The answer is: Tom is a zhorpus") == "Tom is a zhorpus"
    assert extract_codi_pred_answer("Answer:18") == "18"
    assert extract_codi_pred_answer("#### 99") == "99"

    # 7. CLI defaults & backward-compat cfg roundtrip
    args_f = build_argparser().parse_args(["--dataset", "gsm8k"])
    cfg_f = _resolve_train_defaults(args_f)
    assert cfg_f["recipe"] == "faithful" and cfg_f["batch_size"] == 128
    assert cfg_f["weight_decay"] == 0.1 and cfg_f["max_grad_norm"] == 2.0 and cfg_f["lora_dropout"] == 0.1
    assert cfg_f["include_last_cot"] is False and cfg_f["use_bos"] is True and cfg_f["per_layer_std"] is True
    assert cfg_f["max_token_num"] == 200 and cfg_f["skip_non_digit_answer"] is True and cfg_f["use_newline_delims"] is False
    kw_f = codi_build_kwargs_from_cfg(cfg_f)
    assert kw_f["recipe"] == "faithful" and kw_f["per_layer_std"] is True and kw_f["answer_prefix"] == "The answer is:"

    cfg_pq = _resolve_train_defaults(build_argparser().parse_args(["--dataset", "prontoqa"]))
    assert cfg_pq["max_token_num"] == 1000 and cfg_pq["skip_non_digit_answer"] is False and cfg_pq["use_newline_delims"] is True

    kw_old = codi_build_kwargs_from_cfg({"n_latents": 6, "lora_r": 128, "lora_alpha": 32})
    assert kw_old["recipe"] == "legacy"

    # 8. Dataset filter drops non-digit-start answers and > max_token_num
    exs = [
        SimpleNamespace(question="q1", steps=["s1"], answer="42"),
        SimpleNamespace(question="q2", steps=["s1"], answer="-3"),
        SimpleNamespace(question="q3 " * 30, steps=["s1"], answer="7"),
    ]
    kept = filter_codi_train_examples(exs, tok, max_token_num=15, skip_non_digit_answer=True, use_newline_delims=False)
    assert [e.answer for e in kept] == ["42"]


def test_codi_best_val_atomic_resume_and_banner(tmp_path):
    from dlm.train.resume_utils import load_epoch_resume, save_epoch_resume
    from dlm.train.train_codi import (
        _resolve_train_defaults,
        build_argparser,
        format_codi_startup_banner,
        init_best_val_tracking,
        maybe_save_best_val_ckpt,
    )

    # (a) Atomic best_val.pt creation/update on strict improvement, non-overwrite on tie/regression
    m = nn.Linear(4, 2)
    save_names = {"weight", "bias"}
    best_p = tmp_path / "best_val.pt"
    cfg = {"recipe": "faithful", "n_latents": 6}

    with torch.no_grad():
        m.weight.fill_(1.0)
    b_acc, b_ep, saved = maybe_save_best_val_ckpt(best_p, m, save_names, cfg, 10, 1, 0.50, -1.0, 0)
    assert saved is True and b_acc == 0.50 and b_ep == 1 and best_p.exists()
    assert not list(tmp_path.glob("*.tmp.*"))
    ckpt1 = torch.load(best_p, map_location="cpu", weights_only=False)
    assert ckpt1["epoch"] == 1 and ckpt1["step"] == 10 and ckpt1["val_answer_accuracy"] == 0.50
    assert torch.equal(ckpt1["state_dict"]["weight"], torch.ones(2, 4))

    # Tie: must NOT overwrite
    with torch.no_grad():
        m.weight.fill_(2.0)
    b_acc, b_ep, saved = maybe_save_best_val_ckpt(best_p, m, save_names, cfg, 20, 2, 0.50, b_acc, b_ep)
    assert saved is False and b_acc == 0.50 and b_ep == 1
    assert torch.equal(torch.load(best_p, map_location="cpu", weights_only=False)["state_dict"]["weight"], torch.ones(2, 4))

    # Regression: must NOT overwrite
    with torch.no_grad():
        m.weight.fill_(3.0)
    b_acc, b_ep, saved = maybe_save_best_val_ckpt(best_p, m, save_names, cfg, 30, 3, 0.42, b_acc, b_ep)
    assert saved is False and b_acc == 0.50 and b_ep == 1
    assert torch.equal(torch.load(best_p, map_location="cpu", weights_only=False)["state_dict"]["weight"], torch.ones(2, 4))

    # NaN: must NOT overwrite
    b_acc, b_ep, saved = maybe_save_best_val_ckpt(best_p, m, save_names, cfg, 35, 3, float("nan"), b_acc, b_ep)
    assert saved is False and b_acc == 0.50 and b_ep == 1

    # Strict improvement: atomically replaces best_val.pt
    with torch.no_grad():
        m.weight.fill_(4.0)
    b_acc, b_ep, saved = maybe_save_best_val_ckpt(best_p, m, save_names, cfg, 40, 4, 0.65, b_acc, b_ep)
    assert saved is True and b_acc == 0.65 and b_ep == 4
    ckpt4 = torch.load(best_p, map_location="cpu", weights_only=False)
    assert ckpt4["epoch"] == 4 and ckpt4["step"] == 40 and ckpt4["val_answer_accuracy"] == 0.65
    assert torch.equal(ckpt4["state_dict"]["weight"], torch.full((2, 4), 4.0))
    assert not list(tmp_path.glob("*.tmp.*"))

    peaks = list(tmp_path.glob("peak_e1_*.pt"))
    assert len(peaks) == 1 and torch.load(peaks[0], weights_only=False)["epoch"] == 1

    # (b) Resuming from old-format resume_latest.pt lacking best_val_acc / best_val_epoch
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    old_resume = tmp_path / "resume_latest.pt"
    old_hist = [
        {"epoch": 1, "step": 10, "val_answer_accuracy": 0.45},
        {"epoch": 2, "step": 20, "val_answer_accuracy": 0.60},
        {"epoch": 3, "step": 30, "val_answer_accuracy": 0.60},
        {"epoch": 4, "step": 40, "val_answer_accuracy": 0.55},
    ]
    save_epoch_resume(old_resume, m, save_names, opt, None, 4, 40, 400, extra={"epoch_history": old_hist})
    _, _, _, extra = load_epoch_resume(old_resume, m, opt, None)
    assert init_best_val_tracking(extra, extra["epoch_history"]) == (0.60, 2)
    assert init_best_val_tracking({}, []) == (-1.0, 0)
    # New-format extra takes precedence when present
    assert init_best_val_tracking({"best_val_acc": 0.72, "best_val_epoch": 5}, old_hist) == (0.72, 5)

    # (c) Startup banner prints Namespace(...) + device + dtype cleanly
    args = build_argparser().parse_args(["--dataset", "gsm8k", "--seed", "1", "--epochs", "10"])
    resolved = _resolve_train_defaults(args)
    banner = format_codi_startup_banner(args, resolved, total_updates=1000, eff_bs=128, amp_dtype=torch.float32, device=torch.device("cpu"))
    assert "M3 CODI (faithful):" in banner
    assert "Device: cpu" in banner
    assert "dtype=torch.float32" in banner
    assert "Namespace(" in banner and "seed=1" in banner and "recipe='faithful'" in banner and "epochs=10" in banner


def test_codi_projected_next_epoch_time_budget_guard():
    from dlm.train.train_codi import should_stop_for_time_budget

    # (a) Exits cleanly after epoch 1 when remaining_sec < 1.15 * max_epoch_sec (even while remaining_sec > 0)
    # Example: 780m budget, epoch 1 took 516m -> remaining=264m < 1.15*516=593.4m
    stop, reason, rem = should_stop_for_time_budget(
        wall_elapsed_sec=516.0 * 60.0,
        max_run_minutes=780.0,
        max_epoch_sec=516.0 * 60.0,
    )
    assert stop is True and reason == "projected_next_epoch" and rem > 0.0

    # (b) Continues into epoch 2 when remaining_sec >= 1.15 * max_epoch_sec (exact boundary and strictly above)
    stop_eq, reason_eq, rem_eq = should_stop_for_time_budget(
        wall_elapsed_sec=600.0,
        max_run_minutes=19.2,  # 1152s -> remaining = 552s == 1.15 * 480s
        max_epoch_sec=480.0,
    )
    assert stop_eq is False and reason_eq == "" and abs(rem_eq - 552.0) < 1e-6

    stop_hi, reason_hi, rem_hi = should_stop_for_time_budget(
        wall_elapsed_sec=517.0 * 60.0,
        max_run_minutes=1200.0,  # 20h budget -> remaining=683m >= 1.15*517=594.55m
        max_epoch_sec=517.0 * 60.0,
    )
    assert stop_hi is False and reason_hi == "" and rem_hi > 0.0

    # Edge cases: exhausted budget, disabled budget, zero observed epoch time
    stop_zero, reason_zero, rem_zero = should_stop_for_time_budget(600.0, 10.0, 100.0)
    assert stop_zero is True and reason_zero == "budget_reached" and rem_zero == 0.0
    assert should_stop_for_time_budget(9999.0, 0.0, 100.0)[0] is False
    assert should_stop_for_time_budget(100.0, 10.0, 0.0)[0] is False


def test_faithful_eval_guard_and_tail_weighting(tmp_path):
    import pytest
    from dlm.train.train_codi import accumulation_weight, faithful_codi_kwargs, save_once

    for cfg in ({}, {"recipe": "legacy"}, {"recipe": None}):
        with pytest.raises(ValueError, match="faithful"):
            faithful_codi_kwargs(cfg)
    assert faithful_codi_kwargs({"recipe": "faithful"})["recipe"] == "faithful"
    assert [accumulation_weight(i, 14, 4, 8) for i in range(1, 5)] == [0.5, 0.5, 4/6, 2/6]
    assert accumulation_weight(3, 12, 4, 8) == 1
    with pytest.raises(ValueError):
        accumulation_weight(1, 14, 3, 8)
    path = tmp_path / "codi_final.pt"
    save_once({"epoch": 1}, path)
    with pytest.raises(FileExistsError):
        save_once({"epoch": 2}, path)
    assert torch.load(path)["epoch"] == 1
