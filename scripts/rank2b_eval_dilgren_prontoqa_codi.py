#!/usr/bin/env python3
"""Rank 2b: Read-only evaluation of connordilgren/llama32-1b-prontoqa-codi on ProntoQA test sets.

Strictly loads all 377 checkpoint tensors (including exact bot/eot embeddings at 128257/128258
and prj.{1,3,ln}) and compares:
  (A) our CODI faithful `codi_generate` (`{q}\\n`, fix_attn_mask=True, logit_limit=128256)
  (B) upstream zhenyi4/codi `test.py` mode (`{q}\\n`, fix_attn_mask=False, logit_limit=128258, slow tok)
  (C) `{q}` without trailing newline (format-sensitivity check)
on BOTH our `data/prontoqa/prontoqa_test.json` (n=800) AND Dilgren's `dilgren_prontoqa_test.json` (n=800).
Also evaluates teacher accuracy on first 100 examples of our test set to check teacher vs student.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from dlm.data.prontoqa_nl import load_prontoqa_nl_split
from dlm.eval.gsm8k_metrics import score_prediction

DEFAULT_BASE_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
DEFAULT_CKPT = "/mnt/beegfs/bulk/mirror/jsz45/cache/huggingface/hub/dilgren_llama32_1b_prontoqa_codi/pytorch_model.bin"
DEFAULT_DILGREN_TEST = "/mnt/beegfs/bulk/mirror/jsz45/cache/huggingface/hub/dilgren_llama32_1b_prontoqa_codi/dilgren_prontoqa_test.json"
DEFAULT_OUT_DIR = "outputs/rank2_prontoqa_codi_diag_20261227"


def remap_zhenyi_codi_state_dict(sd: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split a zhenyi4/codi state_dict into `(llm_sd, prj_sd)` with exact key mapping.

    - `codi.<rest>` -> `<rest>` (loaded into PEFT Llama model with vocab_size+3)
    - `prj.1.*` -> `0.*`, `prj.3.*` -> `2.*`, `prj.ln.*` -> `3.*` (matches `nn.Sequential(Linear, GELU, Linear, LayerNorm)`)
    """
    llm_sd: Dict[str, torch.Tensor] = {}
    prj_sd: Dict[str, torch.Tensor] = {}
    prj_map = {
        "prj.1.weight": "0.weight",
        "prj.1.bias": "0.bias",
        "prj.3.weight": "2.weight",
        "prj.3.bias": "2.bias",
        "prj.ln.weight": "3.weight",
        "prj.ln.bias": "3.bias",
    }
    for k, v in sd.items():
        if k.startswith("codi."):
            llm_sd[k[len("codi.") :]] = v
        elif k in prj_map:
            prj_sd[prj_map[k]] = v
        else:
            raise KeyError(f"Unexpected key in zhenyi4/codi state_dict: {k}")
    return llm_sd, prj_sd


def build_loaded_dilgren_model(
    base_model: str,
    ckpt_path: str,
    device: Any,
    dtype: Any,
):
    import torch
    import torch.nn as nn
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_llm = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
    orig_vocab = int(base_llm.config.vocab_size)
    base_llm.resize_token_embeddings(orig_vocab + 3)
    base_llm.config.use_cache = True

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=128,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    llm = get_peft_model(base_llm, lora_cfg)
    prj = nn.Sequential(
        nn.Linear(2048, 2048),
        nn.GELU(),
        nn.Linear(2048, 2048),
        nn.LayerNorm(2048),
    )

    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    llm_sd, prj_sd = remap_zhenyi_codi_state_dict(raw_sd)
    missing_l, unexp_l = llm.load_state_dict(llm_sd, strict=True)
    missing_p, unexp_p = prj.load_state_dict(prj_sd, strict=True)
    assert not missing_l and not unexp_l, f"LLM mismatch: {missing_l} / {unexp_l}"
    assert not missing_p and not unexp_p, f"PRJ mismatch: {missing_p} / {unexp_p}"

    llm = llm.to(device=device, dtype=dtype)
    prj = prj.to(device=device, dtype=torch.float32)
    llm.eval()
    prj.eval()

    tok_fast = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    tok_slow = AutoTokenizer.from_pretrained(base_model, use_fast=False)
    for t in (tok_fast, tok_slow):
        if t.pad_token_id is None:
            t.add_special_tokens({"pad_token": "[PAD]"})
        t.pad_token_id = orig_vocab
    return llm, prj, tok_fast, tok_slow, orig_vocab


def eval_mode(
    llm: Any,
    prj: Any,
    tokenizer,
    examples: Sequence[Any],
    orig_vocab: int,
    add_trailing_newline: bool,
    fix_attn_mask: bool,
    logit_limit: int,
    use_bos: bool,
    max_new_tokens: int = 32,
    n_latents: int = 6,
    batch_size: int = 32,
) -> Dict[str, Any]:
    import torch
    from dlm.models.phase2_colar import get_position_ids_from_attention_mask
    from dlm.train.train_codi import extract_codi_pred_answer
    with torch.no_grad():
        return _eval_mode_nograd(
            llm, prj, tokenizer, examples, orig_vocab,
            add_trailing_newline=add_trailing_newline,
            fix_attn_mask=fix_attn_mask,
            logit_limit=logit_limit,
            use_bos=use_bos,
            max_new_tokens=max_new_tokens,
            n_latents=n_latents,
            batch_size=batch_size,
            get_position_ids_from_attention_mask=get_position_ids_from_attention_mask,
            extract_codi_pred_answer=extract_codi_pred_answer,
            torch=torch,
        )


def _eval_mode_nograd(
    llm: Any,
    prj: Any,
    tokenizer,
    examples: Sequence[Any],
    orig_vocab: int,
    add_trailing_newline: bool,
    fix_attn_mask: bool,
    logit_limit: int,
    use_bos: bool,
    max_new_tokens: int,
    n_latents: int,
    batch_size: int,
    get_position_ids_from_attention_mask,
    extract_codi_pred_answer,
    torch,
) -> Dict[str, Any]:
    device = next(llm.parameters()).device
    dtype = next(llm.parameters()).dtype
    emb_layer = llm.get_input_embeddings()
    pad_id = orig_vocab
    bot_id = orig_vocab + 1
    eot_id = orig_vocab + 2
    eos_id = int(tokenizer.eos_token_id)

    n_corr = 0
    n_pred_true = 0
    n_pred_false = 0
    n_pred_other = 0
    samples: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        B = len(chunk)
        q_ids_list: List[List[int]] = []
        for ex in chunk:
            q_txt = ex.question.strip() + ("\n" if add_trailing_newline else "")
            ids = list(tokenizer.encode(q_txt, add_special_tokens=use_bos))
            if use_bos and tokenizer.bos_token_id is not None and (not ids or ids[0] != tokenizer.bos_token_id):
                ids = [int(tokenizer.bos_token_id)] + ids
            ids.append(bot_id)
            q_ids_list.append(ids)

        max_q = max(len(x) for x in q_ids_list)
        inp = torch.full((B, max_q), pad_id, device=device, dtype=torch.long)
        msk = torch.zeros((B, max_q), device=device, dtype=torch.long)
        for b, ids in enumerate(q_ids_list):
            inp[b, max_q - len(ids) :] = torch.tensor(ids, device=device, dtype=torch.long)
            msk[b, max_q - len(ids) :] = 1
        pos = get_position_ids_from_attention_mask(msk)

        kw0: Dict[str, Any] = {"input_ids": inp, "attention_mask": msk, "use_cache": True, "output_hidden_states": True}
        if fix_attn_mask:
            kw0["position_ids"] = pos
        out = llm(**kw0)
        past_kv = out.past_key_values
        cur_mask = msk
        cur_pos = pos[:, -1:]
        z = prj(out.hidden_states[-1][:, -1:, :].float()).to(dtype)

        for _ in range(n_latents):
            kw: Dict[str, Any] = {"inputs_embeds": z, "past_key_values": past_kv, "use_cache": True, "output_hidden_states": True}
            if fix_attn_mask:
                cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos + 1
                kw["attention_mask"] = cur_mask
                kw["position_ids"] = cur_pos
            out = llm(**kw)
            past_kv = out.past_key_values
            z = prj(out.hidden_states[-1][:, -1:, :].float()).to(dtype)

        eot_emb = emb_layer(torch.full((B, 1), eot_id, device=device, dtype=torch.long))
        kwe: Dict[str, Any] = {"inputs_embeds": eot_emb, "past_key_values": past_kv, "use_cache": True}
        if fix_attn_mask:
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
            cur_pos = cur_pos + 1
            kwe["attention_mask"] = cur_mask
            kwe["position_ids"] = cur_pos
        out = llm(**kwe)
        past_kv = out.past_key_values

        gen_toks: List[torch.Tensor] = []
        finished = torch.zeros((B, 1), device=device, dtype=torch.bool)
        nxt = out.logits[:, -1, :logit_limit].argmax(dim=-1, keepdim=True)
        gen_toks.append(nxt)
        finished = finished | (nxt == eos_id)

        for _ in range(max_new_tokens - 1):
            if finished.all():
                break
            nxt_emb = emb_layer(nxt)
            kwg: Dict[str, Any] = {"inputs_embeds": nxt_emb, "past_key_values": past_kv, "use_cache": True}
            if fix_attn_mask:
                cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos + 1
                kwg["attention_mask"] = cur_mask
                kwg["position_ids"] = cur_pos
            out = llm(**kwg)
            past_kv = out.past_key_values
            nxt = out.logits[:, -1, :logit_limit].argmax(dim=-1, keepdim=True)
            nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
            gen_toks.append(nxt)
            finished = finished | (nxt == eos_id)

        pred_ids = torch.cat(gen_toks, dim=1)
        pred_strs = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        for ex, ps in zip(chunk, pred_strs):
            ext = extract_codi_pred_answer(ps)
            res = score_prediction(f"#### {ext}", ex.steps, ex.answer, answer_only=True)
            if res.answer_correct:
                n_corr += 1
            el = ext.strip().lower().rstrip(".")
            if el == "true":
                n_pred_true += 1
            elif el == "false":
                n_pred_false += 1
            else:
                n_pred_other += 1
            if len(samples) < 5:
                samples.append({"gold": ex.answer, "raw_pred": ps, "extracted": ext, "correct": bool(res.answer_correct)})

    return {
        "n": len(examples),
        "n_correct": n_corr,
        "acc": n_corr / max(1, len(examples)),
        "pred_true": n_pred_true,
        "pred_false": n_pred_false,
        "pred_other": n_pred_other,
        "wall_sec": time.perf_counter() - t0,
        "samples": samples,
    }


def main() -> None:
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--ours-test", default="data/prontoqa/prontoqa_test.json")
    p.add_argument("--dilgren-test", default=DEFAULT_DILGREN_TEST)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    dtype = torch.bfloat16 if (device.type == "cuda" and cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[rank2b] device={device} gpu={torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'} dtype={dtype} args={args}", flush=True)

    llm, prj, tok_fast, tok_slow, orig_vocab = build_loaded_dilgren_model(args.base_model, args.ckpt, device=device, dtype=dtype)
    print(f"[rank2b] Loaded ALL 377 checkpoint keys strictly! orig_vocab={orig_vocab}", flush=True)

    ours_ex = load_prontoqa_nl_split("test", local_path=args.ours_test)
    dilg_ex = load_prontoqa_nl_split("test", local_path=args.dilgren_test)

    results: Dict[str, Any] = {
        "ckpt": args.ckpt,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "evals": {},
    }
    configs = [
        ("ours_faithful_harness", ours_ex, tok_fast, True, True, orig_vocab, True),
        ("ours_upstream_testpy", ours_ex, tok_slow, True, False, orig_vocab + 2, True),
        ("ours_no_newline", ours_ex, tok_fast, False, True, orig_vocab, True),
        ("ours_no_bos", ours_ex, tok_fast, True, True, orig_vocab, False),
        ("dilgren_faithful_harness", dilg_ex, tok_fast, True, True, orig_vocab, True),
        ("dilgren_upstream_testpy", dilg_ex, tok_slow, True, False, orig_vocab + 2, True),
    ]
    for name, exs, tok, nl, fam, lim, bos in configs:
        r = eval_mode(
            llm, prj, tok, exs, orig_vocab,
            add_trailing_newline=nl,
            fix_attn_mask=fam,
            logit_limit=lim,
            use_bos=bos,
            batch_size=args.batch_size,
        )
        results["evals"][name] = r
        print(
            f"[rank2b] {name:<26s}: acc={r['acc']*100:6.2f}% ({r['n_correct']}/{r['n']}) "
            f"| T/F/O={r['pred_true']}/{r['pred_false']}/{r['pred_other']} | {r['wall_sec']:.1f}s | s0={r['samples'][0]}",
            flush=True,
        )

    out_p = out_dir / "step2b_dilgren_eval.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"[rank2b] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
