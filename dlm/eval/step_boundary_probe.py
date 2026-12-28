"""Phase 1b Gap Closure: Per-step probe accuracy for boundary-split vs. whole steps."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dlm.data.gsm8k_aug import GSM8KExample, load_gsm8k_aug_splits
from dlm.eval.colar_probe import (
    CoLaRProbeDecoder,
    ProbeTraceDataset,
    compress_embeddings_sqrt_mean,
    has_trailing_junk,
    load_colar_model,
    make_probe_collate,
    slice_fr_latents,
    teacher_forced_colar_embeds,
    truncate_at_first_eos,
)
from dlm.eval.gsm8k_metrics import extract_steps, nums_equal


class _NewlineTraceDataset(Dataset):
    """Exact match to official CoLaR's `\"\\n\".join(ex.steps)` step tokenization."""

    def __init__(self, examples: Sequence[GSM8KExample], tokenizer, max_cot_len: int = 192):
        self.items = []
        for ex in examples:
            trace_str = "\n".join(s.strip() for s in ex.steps if s.strip())
            t_ids = tokenizer.encode(trace_str, add_special_tokens=False)[:max_cot_len]
            if t_ids:
                self.items.append((t_ids, ex))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def compute_step_token_spans(steps: Sequence[str], tokenizer, sep: str = " ") -> List[Tuple[int, int]]:
    """Return [start_tok, end_tok) token spans matching `sep.join(steps)` tokenization."""
    clean = [s.strip() for s in steps if s and s.strip()]
    spans: List[Tuple[int, int]] = []
    prev_len = 0
    for idx in range(len(clean)):
        prefix_ids = tokenizer.encode(sep.join(clean[: idx + 1]), add_special_tokens=False)
        end_len = len(prefix_ids)
        spans.append((prev_len, end_len))
        prev_len = end_len
    return spans


def classify_steps_against_chunks(spans: Sequence[Tuple[int, int]], c: int) -> Dict[str, object]:
    """Classify each step as unsplit vs split across c-chunks, and count boundary-crossing chunks."""
    if not spans:
        return {"n_chunks": 0, "n_crossing_chunks": 0, "step_tags": []}

    tot_tokens = max(end for _, end in spans)
    if tot_tokens == 0:
        return {"n_chunks": 0, "n_crossing_chunks": 0, "step_tags": []}

    # Map each token index to its owning step index
    tok_to_step = [-1] * tot_tokens
    for s_idx, (lo, hi) in enumerate(spans):
        for p in range(lo, hi):
            tok_to_step[p] = s_idx

    n_chunks = (tot_tokens + c - 1) // c
    chunk_crosses: List[bool] = []
    for k in range(n_chunks):
        chunk_steps = {tok_to_step[p] for p in range(k * c, min(tot_tokens, (k + 1) * c)) if tok_to_step[p] >= 0}
        chunk_crosses.append(len(chunk_steps) > 1)

    step_tags: List[Dict[str, bool]] = []
    for lo, hi in spans:
        if hi <= lo:
            step_tags.append({"is_split": False, "is_contaminated": False})
            continue
        c_first = lo // c
        c_last = (hi - 1) // c
        is_split = c_first != c_last
        is_contaminated = any(chunk_crosses[k] for k in range(c_first, c_last + 1))
        step_tags.append({"is_split": is_split, "is_contaminated": is_contaminated})

    return {
        "n_chunks": n_chunks,
        "n_crossing_chunks": sum(1 for x in chunk_crosses if x),
        "step_tags": step_tags,
    }


def score_steps_split_vs_whole(
    pred_texts: Sequence[str],
    examples: Sequence[GSM8KExample],
    tokenizer,
    c: int,
    sep: str = " ",
) -> Dict[str, object]:
    """Compute crossing fraction plus exact per-step accuracy for split vs. whole steps."""
    tot_chunks, cross_chunks = 0, 0
    buckets = {
        "split": [0, 0],          # [correct, total]
        "unsplit": [0, 0],
        "contaminated": [0, 0],
        "clean_whole": [0, 0],
    }

    for pred_str, ex in zip(pred_texts, examples):
        gold_parsed = extract_steps(ex.steps)
        pred_parsed = extract_steps(pred_str)
        spans = compute_step_token_spans(ex.steps, tokenizer, sep=sep)
        info = classify_steps_against_chunks(spans, c=c)
        tot_chunks += info["n_chunks"]
        cross_chunks += info["n_crossing_chunks"]

        for idx, (_, _, g_val) in enumerate(gold_parsed):
            if idx >= len(info["step_tags"]):
                break
            tag = info["step_tags"][idx]
            hit = int(idx < len(pred_parsed) and nums_equal(pred_parsed[idx][2], g_val))
            k_split = "split" if tag["is_split"] else "unsplit"
            buckets[k_split][0] += hit
            buckets[k_split][1] += 1
            k_cont = "contaminated" if tag["is_contaminated"] else "clean_whole"
            buckets[k_cont][0] += hit
            buckets[k_cont][1] += 1

    out: Dict[str, object] = {
        "c": c,
        "n_chunks": tot_chunks,
        "n_crossing_chunks": cross_chunks,
        "crossing_fraction": cross_chunks / max(1, tot_chunks),
    }
    for name, (ok, tot) in buckets.items():
        out[f"{name}_correct"] = ok
        out[f"{name}_total"] = tot
        out[f"{name}_acc"] = (ok / tot) if tot > 0 else None
    return out


def train_or_load_probe(
    colar_model,
    train_examples: Sequence[GSM8KExample],
    probe_path: Path,
    c: int,
    probe_steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    unified_probe: bool = True,
) -> CoLaRProbeDecoder:
    tok = colar_model.tokenizer
    embed_layer = colar_model.embedding
    hidden_size = colar_model.llm.config.hidden_size
    if unified_probe:
        probe = CoLaRProbeDecoder(
            vocab_size=len(tok),
            hidden_size=hidden_size,
            d_probe=min(512, hidden_size * 2),
            max_tokens=224,
            n_layers=4,
            frozen_embed_weight=embed_layer.weight,
        ).to(device)
    else:
        probe = CoLaRProbeDecoder(vocab_size=len(tok), hidden_size=hidden_size, d_probe=512, max_tokens=224).to(device)
    if probe_path.exists():
        probe.load_state_dict(torch.load(probe_path, map_location=device, weights_only=True))
        return probe

    probe_path.parent.mkdir(parents=True, exist_ok=True)
    ds = _NewlineTraceDataset(list(train_examples), tok, max_cot_len=192) if unified_probe else ProbeTraceDataset(list(train_examples), tok, max_cot_len=192)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=make_probe_collate(tok.pad_token_id), drop_last=True)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.01)
    step = 0
    probe.train()
    while step < probe_steps:
        for batch in loader:
            ids, mask, labels = batch["ids"].to(device), batch["mask"].to(device), batch["labels"].to(device)
            with torch.no_grad():
                tok_emb = embed_layer(ids)
                gold_comp, _, _ = compress_embeddings_sqrt_mean(tok_emb, mask, ids, c=c, pad_id=tok.pad_token_id)
            logits = probe(gold_comp, out_len=labels.shape[1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
            step += 1
            if step == 1 or step % 1000 == 0:
                print(f"  [boundary_probe c={c}] step {step:4d}/{probe_steps} | loss={float(loss.detach()):.4f}")
            if step >= probe_steps:
                break
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = probe_path.with_name(f"{probe_path.name}.tmp.{os.getpid()}")
    torch.save(probe.state_dict(), tmp_p)
    tmp_p.replace(probe_path)
    return probe


def parse_args():
    p = argparse.ArgumentParser(description="Phase 1b Split-vs-Whole Step Accuracy Breakdown")
    p.add_argument("--colar-dir", required=True, help="Path to external CoLaR repository checkout")
    p.add_argument("--ckpt", required=True, help="Path to trained CoLaR checkpoint (.ckpt)")
    p.add_argument("--hparams", required=True, help="Path to CoLaR hparams.yaml")
    p.add_argument("--probe-dir", default="outputs/phase1b_step_boundary_probes")
    p.add_argument("--factors", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--probe-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-prefix", default="outputs/phase1b_step_boundary_breakdown")
    p.add_argument("--legacy-3l-untied", action="store_true", help="Use legacy 3L untied probe instead of unified 4L tied probe")
    p.add_argument("--eos-fixed", action="store_true", help="Decode fixed max_tokens=192 and truncate at first predicted EOS; write *_eos_fixed.{json,txt}")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    base_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32

    colar_model = load_colar_model(args.colar_dir, args.ckpt, args.hparams, device, base_dtype)
    tok = colar_model.tokenizer
    embed_layer = colar_model.embedding
    splits = load_gsm8k_aug_splits(mode="cot", seed=args.seed)

    reports = {}
    lines = [
        "=========================================================================================",
        " Phase 1b Step-Boundary Breakdown: Split vs. Whole Steps (Official CoLaR, GSM8K Test)",
        "=========================================================================================",
    ]

    for c in args.factors:
        unified = not args.legacy_3l_untied
        probe_suffix = "_4l_tied" if unified else "_3l_untied"
        probe_path = Path(args.probe_dir) / f"probe_c{c}{probe_suffix}.pt"
        if unified and not probe_path.exists():
            alt_unified = Path("outputs/track_a_unified_probe") / f"probe_c{c}.pt"
            if alt_unified.exists():
                probe_path = alt_unified
        probe = train_or_load_probe(
            colar_model,
            splits["train"],
            probe_path,
            c,
            args.probe_steps,
            args.batch_size,
            args.lr,
            device,
            unified_probe=unified,
        )
        probe.eval()
        colar_model.model_kwargs.latent_generation_config.compression_factor = c
        ds = _NewlineTraceDataset(splits["test"], tok, max_cot_len=192) if unified else ProbeTraceDataset(splits["test"], tok, max_cot_len=192)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=make_probe_collate(tok.pad_token_id))
        if args.eos_fixed and unified:
            print(f"[warn] step_boundary_probe unified=True uses _NewlineTraceDataset (no EOS supervision in existing probe checkpoints)", flush=True)

        eos_id = getattr(tok, "eos_token_id", None)
        bos_id = getattr(tok, "bos_token_id", None)
        hit_eos = {"recon": 0, "tf": 0, "fr": 0}
        junk = {"recon": 0, "tf": 0, "fr": 0}
        recon_strs, tf_strs, fr_strs, all_exs = [], [], [], []
        for batch in loader:
            ids, mask = batch["ids"].to(device), batch["mask"].to(device)
            out_len = 192 if args.eos_fixed else ids.shape[1]
            questions = [ex.question for ex in batch["examples"]]
            with torch.no_grad():
                tok_emb = embed_layer(ids)
                gold_comp, gold_mask, _ = compress_embeddings_sqrt_mean(tok_emb, mask, ids, c=c, pad_id=tok.pad_token_id)
                tf_comp = teacher_forced_colar_embeds(colar_model, questions, gold_comp, gold_mask, c=c)
                gen_out = colar_model.latent_generate(questions=questions, rl_mode=True)
                fr_comp = slice_fr_latents(gen_out[2], gen_out[3], gold_comp.shape[1])

                r_ids = probe(gold_comp, out_len=out_len).argmax(-1).cpu()
                t_ids = probe(tf_comp, out_len=out_len).argmax(-1).cpu()
                f_ids = probe(fr_comp, out_len=out_len).argmax(-1).cpu()

            for key, mat, dst in (("recon", r_ids, recon_strs), ("tf", t_ids, tf_strs), ("fr", f_ids, fr_strs)):
                for x, ex in zip(mat, batch["examples"]):
                    if args.eos_fixed:
                        trunc = truncate_at_first_eos(x, eos_id, bos_id=bos_id)
                        if len(trunc) < int(x.numel()):
                            hit_eos[key] += 1
                        s = tok.decode(trunc, skip_special_tokens=True)
                    else:
                        s = tok.decode(x, skip_special_tokens=True)
                    if has_trailing_junk(s, ex.steps):
                        junk[key] += 1
                    dst.append(s)
            all_exs.extend(batch["examples"])

        sep = "\n" if unified else " "
        res_recon = score_steps_split_vs_whole(recon_strs, all_exs, tok, c, sep=sep)
        res_tf = score_steps_split_vs_whole(tf_strs, all_exs, tok, c, sep=sep)
        res_fr = score_steps_split_vs_whole(fr_strs, all_exs, tok, c, sep=sep)
        reports[f"c={c}"] = {
            "recon": res_recon,
            "teacher_forced": res_tf,
            "free_running": res_fr,
            "eos_stop": args.eos_fixed,
            "dataset_has_eos": not unified,
            "fixed_out_len": 192 if args.eos_fixed else None,
            "n_hit_eos": hit_eos,
            "trailing_junk_count": junk,
        }

        def _fmt(v):
            return f"{v*100:5.2f}%" if v is not None else "  N/A "

        lines.append(
            f"c={c} | Cross={res_recon['crossing_fraction']*100:5.2f}% "
            f"| Recon(Whole/Split)={_fmt(res_recon['unsplit_acc'])}/{_fmt(res_recon['split_acc'])} "
            f"| TF(Whole/Split)={_fmt(res_tf['unsplit_acc'])}/{_fmt(res_tf['split_acc'])} "
            f"| FR(Whole/Split)={_fmt(res_fr['unsplit_acc'])}/{_fmt(res_fr['split_acc'])} "
            f"| CleanChunk vs Contam(FR)={_fmt(res_fr['clean_whole_acc'])}/{_fmt(res_fr['contaminated_acc'])}"
        )

    lines.append("=========================================================================================")
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    suffix = "_eos_fixed" if args.eos_fixed else ""
    out_json = Path(f"{args.out_prefix}{suffix}.json")
    out_txt = Path(f"{args.out_prefix}{suffix}.txt")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(reports, indent=2))
    out_txt.write_text(text)


if __name__ == "__main__":
    main()
