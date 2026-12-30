"""CPU checks for the GSM8K comparison, independent of cluster storage."""
from types import SimpleNamespace

import pytest
import torch

from dlm.train import train_codi as tr
from scripts import check_codi_inputs as inputs, current_runs


class Tokens:
    def encode(self, text):
        return list(text)


def test_training_identity_includes_order_and_cutoff():
    rows = [SimpleNamespace(question="q" * n, steps=["a", "b"], answer="4") for n in (196, 197)]
    rows.append(SimpleNamespace(question="q", steps=["a", "b"], answer="-4"))
    raw = dict(question=[r.question for r in rows], cot=["a b"] * 3, answer=["4", "4", "-4"])
    cfg = tr._resolve_train_defaults(tr.build_argparser().parse_args(current_runs.train_args("epoch1-0")))
    count, _ = inputs.check_train(rows, raw, Tokens(), cfg)
    assert count == 1
    with pytest.raises(ValueError, match="selection"):
        inputs.check_train(rows, raw, Tokens(), dict(cfg, max_token_num=201))
    with pytest.raises(ValueError, match="text"):
        inputs.check_train(rows[::-1], raw, Tokens(), cfg)


def test_eval_whitespace_and_label_are_separate_checks():
    example = SimpleNamespace(question="One.  Two?", answer="1000")
    raw = dict(question=example.question, answer="working\n#### 1,000")
    assert inputs.check_test([example], [raw], Tokens()) == [0]
    with pytest.raises(ValueError, match="gold"):
        inputs.check_test([example], [dict(raw, answer="#### 1001")], Tokens())
    with pytest.raises(ValueError):
        inputs.check_test([example], [], Tokens())


def test_training_slice_contract():
    for task in current_runs.TASKS:
        if not task.startswith("epoch"):
            continue
        args = tr.build_argparser().parse_args(current_runs.train_args(task))
        cfg = tr._resolve_train_defaults(args)
        kwargs = tr.codi_build_kwargs_from_cfg(cfg)
        assert set(kwargs["target_modules"]) == {
            "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"
        }
        expected = dict(recipe="faithful", n_latents=6, lora_r=128, lora_alpha=32,
                        lora_dropout=.1, prj_dim=2048, prj_dropout=0., prj_no_ln=False,
                        use_proj=True, teacher_weight=1., student_weight=1., kd_weight=20.,
                        use_bos=True, leading_space_answer=True, answer_prefix="The answer is:",
                        per_layer_std=True, include_embed_layer_kd=True, include_last_cot=False,
                        use_newline_delims=False, freeze_special_embeds=True, generate_from_eot=True)
        assert {k: kwargs[k] for k in expected} == expected
        assert cfg["max_token_num"] == 200 and cfg["skip_non_digit_answer"]
        assert cfg["warmup_frac"] == .03 and not cfg["no_cosine_decay"]
        assert cfg["weight_decay"] == .1 and cfg["max_grad_norm"] == 2.


def test_effective_batch_does_not_determine_kd():
    # Controlled counterexample for per-microbatch normalization in src/model.py:355-368.
    teacher = torch.tensor([[[-1., 1.]], [[-10., 10.]]]).repeat_interleave(16, dim=0)
    student = teacher + .25
    loss = tr.CODI._compute_kd_loss
    model = SimpleNamespace(per_layer_std=True)
    full = loss(model, student, teacher)
    chunked = torch.stack([loss(model, s, t) for s, t in zip(student.chunk(4), teacher.chunk(4))]).mean()
    assert not torch.isclose(full, chunked)
