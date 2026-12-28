#!/usr/bin/env python3
"""Rank 2a (CPU): Inspect raw ProntoQA CODI training examples from our exact loader.

Prints decoded teacher/student token sequences, -100 label masks, and exact `distill_pos`
tokens for True and False examples. Read-only; zero GPU compute required.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from dlm.data.prontoqa_nl import load_prontoqa_nl_split
from dlm.models.codi import CODI

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"


class _DummyConfig:
    hidden_size = 2048


class _DummyLLM(torch.nn.Module):
    """Minimal stub so CODI token formatting runs on CPU without loading 1B weights."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.config = _DummyConfig()
        self.emb = torch.nn.Embedding(vocab_size, self.config.hidden_size)

    def get_input_embeddings(self):
        return self.emb


def _fmt_masked_tokens(tokenizer, ids: List[int], labels: List[int], distill_idx: int) -> List[str]:
    out: List[str] = []
    for pos, (tid, lbl) in enumerate(zip(ids, labels)):
        tok_s = tokenizer.decode([tid], skip_special_tokens=False)
        mask_tag = "IGN(-100)" if lbl == -100 else f"SUP({tokenizer.decode([lbl], skip_special_tokens=False)!r})"
        star = " <-- DISTILL_POS" if pos == distill_idx else ""
        if pos >= max(0, distill_idx - 12) or pos < 8 or lbl != -100 or pos == distill_idx:
            out.append(f"  [{pos:3d}] id={tid:6d} {tok_s!r:20s} | {mask_tag}{star}")
    return out


def inspect_examples(
    model_name: str,
    split_path: str,
    n_true: int = 2,
    n_false: int = 2,
    use_newline_delims: bool = True,
) -> Dict[str, Any]:
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    orig_vocab = int(AutoConfig.from_pretrained(model_name).vocab_size)
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "[PAD]"})
    tok.pad_token_id = orig_vocab

    dummy_llm = _DummyLLM(orig_vocab + 3)
    codi = CODI(
        llm=dummy_llm,
        tokenizer=tok,
        n_latents=6,
        recipe="faithful",
        use_newline_delims=use_newline_delims,
        orig_vocab_size=orig_vocab,
        pad_token_id=orig_vocab,
    )

    examples = load_prontoqa_nl_split("train", local_path=split_path)
    picked = []
    ct, cf = 0, 0
    for idx, ex in enumerate(examples):
        ans_l = ex.answer.strip().lower()
        if ans_l == "true" and ct < n_true:
            picked.append((idx, ex))
            ct += 1
        elif ans_l == "false" and cf < n_false:
            picked.append((idx, ex))
            cf += 1
        if ct >= n_true and cf >= n_false:
            break

    report: Dict[str, Any] = {
        "recipe": codi.recipe,
        "use_bos": codi.use_bos,
        "use_newline_delims": codi.use_newline_delims,
        "include_last_cot": codi.include_last_cot,
        "leading_space_answer": codi.leading_space_answer,
        "answer_prefix": codi.answer_prefix,
        "prefix_ids": codi.prefix_ids,
        "prefix_decoded": [tok.decode([i]) for i in codi.prefix_ids],
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": codi._pad_id(),
        "orig_vocab_size": orig_vocab,
        "examples": [],
    }

    print("=" * 96)
    print(f"Rank 2a ProntoQA CODI Faithful Loader Inspection (split={split_path}, total={len(examples)})")
    print(
        f"bos={tok.bos_token_id} eos={tok.eos_token_id} pad={codi._pad_id()} orig_vocab={orig_vocab} "
        f"use_bos={codi.use_bos} newline={codi.use_newline_delims} incl_last_cot={codi.include_last_cot} "
        f"leading_space={codi.leading_space_answer} prefix={codi.answer_prefix!r} -> {report['prefix_decoded']}"
    )
    print("=" * 96)

    for idx, ex in picked:
        q_ids = codi._encode_question(ex.question)
        s_clean = codi._format_cot_text("\n".join(ex.steps))
        s_ids = list(tok.encode(s_clean, add_special_tokens=False)) if s_clean else []
        a_core, ans_off = codi._encode_answer_with_distill_offset(ex.answer)
        t_ids, t_mask, t_pos, t_lbl, t_distill_idx = codi._build_teacher_inputs(
            [q_ids], ["\n".join(ex.steps)], [ex.answer], device=torch.device("cpu")
        )
        a_ids, a_mask, a_lbl, s_distill_off = codi._build_student_answer_inputs(
            [ex.answer], device=torch.device("cpu")
        )
        ti = t_ids[0].tolist()
        tl = t_lbl[0].tolist()
        td_idx = int(t_distill_idx[0])

        # Student tail sequence is [<eot>, *prefix_ids, *a_core, eos]
        eot_placeholder = -2
        s_tail_ids = [eot_placeholder] + a_ids[0].tolist()
        s_tail_lbl = [-100] + a_lbl[0].tolist()
        sd_off = int(s_distill_off[0])

        teacher_decoded = tok.decode(ti, skip_special_tokens=False)
        teacher_sup_decoded = tok.decode([x for x in tl if x != -100], skip_special_tokens=False)
        student_sup_decoded = tok.decode([x for x in s_tail_lbl if x != -100], skip_special_tokens=False)
        t_distill_tok = tok.decode([ti[td_idx]], skip_special_tokens=False)
        t_next_tok = tok.decode([ti[td_idx + 1]], skip_special_tokens=False) if td_idx + 1 < len(ti) else "<END>"
        s_distill_tok = "<eot>" if s_tail_ids[sd_off] == eot_placeholder else tok.decode([s_tail_ids[sd_off]], skip_special_tokens=False)
        s_next_tok = tok.decode([s_tail_ids[sd_off + 1]], skip_special_tokens=False) if sd_off + 1 < len(s_tail_ids) else "<END>"

        print(f"\n--- Example idx={idx} | gold={ex.answer!r} | n_steps={len(ex.steps)} ---")
        print(f"RAW_QUESTION (len={len(ex.question)}): {ex.question!r}")
        print(f"RAW_STEPS ({len(ex.steps)}): {ex.steps}")
        print(f"FORMAT_COT_TEXT (incl_last={codi.include_last_cot}): {s_clean!r}")
        print(f"ENC_ANSWER: a_core={a_core} ({[tok.decode([i]) for i in a_core]}), ans_off={ans_off}")
        print(f"TEACHER len={len(ti)} | q_len={len(q_ids)} | s_len={len(s_ids)} | prefix_len={len(codi.prefix_ids)} | a_len={len(a_core)+1}")
        print(f"TEACHER_DISTILL_POS={td_idx}: tok={t_distill_tok!r} (id={ti[td_idx]}) -> predicts next={t_next_tok!r} (id={ti[td_idx+1]})")
        print(f"STUDENT_DISTILL_OFF={sd_off} (in [<eot>, prefix, ans, eos]): tok={s_distill_tok!r} -> predicts next={s_next_tok!r}")
        print(f"TEACHER_DECODED_HEAD: {teacher_decoded[:220]!r}")
        print(f"TEACHER_DECODED_TAIL: {teacher_decoded[-220:]!r}")
        print(f"TEACHER_SUPERVISED (label!=-100, n={sum(1 for x in tl if x!=-100)}): {teacher_sup_decoded!r}")
        print(f"STUDENT_SUPERVISED (label!=-100, n={sum(1 for x in s_tail_lbl if x!=-100)}): {student_sup_decoded!r}")
        print("TEACHER_TAIL_TOKENS (mask + distill):")
        for ln in _fmt_masked_tokens(tok, ti, tl, td_idx)[-20:]:
            print(ln)
        print("STUDENT_TAIL_TOKENS ([<eot>, prefix, ans, eos]):")
        for p_i, (tid, lbl) in enumerate(zip(s_tail_ids, s_tail_lbl)):
            ts = "<eot>" if tid == eot_placeholder else tok.decode([tid], skip_special_tokens=False)
            mt = "IGN(-100)" if lbl == -100 else f"SUP({tok.decode([lbl], skip_special_tokens=False)!r})"
            star = " <-- DISTILL_POS" if p_i == sd_off else ""
            print(f"  [{p_i:2d}] id={tid:6d} {ts!r:20s} | {mt}{star}")

        # Also check what zhenyi4/codi raw tokenization looks like for comparison
        raw_q = f"{ex.question.strip()}\n"
        raw_cot = "\n".join(s.strip() for s in ex.steps[:-1]) + "\n"
        raw_ans = f"The answer is: {ex.answer.strip()}"
        print(f"JOINT_VS_SEPARATE_LEN: joint={len(tok.encode(raw_q + raw_cot + raw_ans))} vs separate={len(q_ids) + len(s_ids) + len(codi.prefix_ids) + len(a_core)}")

        # Check raw teacher label shift: remember Llama shifts logits[:-1] vs labels[1:]
        assert tl[td_idx + 1] == a_core[ans_off], f"Distill target mismatch: {tl[td_idx+1]} vs {a_core[ans_off]}"
        assert s_tail_lbl[sd_off + 1] == a_core[ans_off], "Student distill target mismatch"

        report["examples"].append(
            {
                "idx": idx,
                "gold": ex.answer,
                "question": ex.question,
                "steps": ex.steps,
                "teacher_len": len(ti),
                "q_len": len(q_ids),
                "s_len": len(s_ids),
                "teacher_distill_idx": td_idx,
                "teacher_distill_tok": t_distill_tok,
                "teacher_next_tok": t_next_tok,
                "student_distill_off": sd_off,
                "student_distill_tok": s_distill_tok,
                "student_next_tok": s_next_tok,
                "teacher_supervised_text": teacher_sup_decoded,
                "student_supervised_text": student_sup_decoded,
                "a_core_ids": a_core,
                "a_core_toks": [tok.decode([i]) for i in a_core],
                "n_student_supervised_toks": sum(1 for x in s_tail_lbl if x != -100),
                "n_teacher_supervised_toks": sum(1 for x in tl if x != -100),
            }
        )

    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--split-path", default="data/prontoqa/prontoqa_train.json")
    p.add_argument("--n-true", type=int, default=2)
    p.add_argument("--n-false", type=int, default=2)
    p.add_argument("--out-json", default="outputs/rank2_prontoqa_codi_diag_20261227/step2a_loader_inspection.json")
    args = p.parse_args()
    rep = inspect_examples(args.model_name, args.split_path, args.n_true, args.n_false)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[step2a] Saved {out_p}")


if __name__ == "__main__":
    main()
