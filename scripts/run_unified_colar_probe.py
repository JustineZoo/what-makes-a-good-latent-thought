"""Track A: Unified CoLaR Probe (Gate B architecture) over c in {1, 2, 3, 5}.

Fixes the Gate A vs Gate B probe discrepancy by using one unified probe architecture:
  - CoLaRProbeDecoder(d_probe=512, n_layers=4, frozen_embed_weight=colar_model.embedding.weight)
  - CoLaR's exact newline-joined step tokenization ("\n".join(ex.steps))
  - 4,000 probe training steps, batch_size=16 (via micro_bs=8 x grad_accum=2 for V100 safety)
  - Evaluates Reconstruction Ceiling (reported as lower bound), Teacher-Forced, and Free-Running
    at c in {1, 2, 3, 5} on official GSM8K-Aug test (n=1,319).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dlm.data.gsm8k_aug import GSM8KExample, load_gsm8k_aug_splits
from dlm.eval.colar_probe import (
    CoLaRProbeDecoder,
    compress_embeddings_sqrt_mean,
    load_colar_model,
    make_probe_collate,
    teacher_forced_colar_embeds,
)
from dlm.eval.gsm8k_metrics import score_prediction, summarize_results


class CoLaRNewlineTraceDataset(Dataset):
    """Exact match to official CoLaR's `\"\\n\".join(ex.steps)` step tokenization."""

    def __init__(self, examples: List[GSM8KExample], tokenizer, max_cot_len: int = 192):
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


def evaluate_factor_c_unified(
    colar_model,
    probe: CoLaRProbeDecoder,
    examples: List[GSM8KExample],
    c: int,
    device: torch.device,
    batch_size: int = 8,
    max_cot_len: int = 192,
) -> Dict[str, object]:
    probe.eval()
    colar_model.model_kwargs.latent_generation_config.compression_factor = c
    tok = colar_model.tokenizer
    embed_layer = colar_model.embedding

    ds = CoLaRNewlineTraceDataset(examples, tok, max_cot_len=max_cot_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_probe_collate(tok.pad_token_id))

    recon_res, tf_res, fr_res = [], [], []
    for batch in loader:
        ids = batch["ids"].to(device)
        mask = batch["mask"].to(device)
        out_len = ids.shape[1]
        questions = [ex.question for ex in batch["examples"]]

        with torch.no_grad():
            tok_emb = embed_layer(ids)
            gold_comp, gold_mask, _ = compress_embeddings_sqrt_mean(tok_emb, mask, ids, c=c, pad_id=tok.pad_token_id)
            tf_comp = teacher_forced_colar_embeds(colar_model, questions, gold_comp, gold_mask, c=c)

            gen_out = colar_model.latent_generate(questions=questions, rl_mode=True)
            fr_comp = gen_out[2]
            m = gold_comp.shape[1]
            if fr_comp.shape[1] < m:
                fr_comp = F.pad(fr_comp, (0, 0, 0, m - fr_comp.shape[1]))
            else:
                fr_comp = fr_comp[:, :m, :]

            recon_ids = probe(gold_comp, out_len=out_len).argmax(dim=-1).cpu()
            tf_ids = probe(tf_comp, out_len=out_len).argmax(dim=-1).cpu()
            fr_ids = probe(fr_comp, out_len=out_len).argmax(dim=-1).cpu()

        for r_row, t_row, f_row, ex in zip(recon_ids, tf_ids, fr_ids, batch["examples"]):
            recon_res.append(score_prediction(tok.decode(r_row, skip_special_tokens=True), ex.steps, ex.answer))
            tf_res.append(score_prediction(tok.decode(t_row, skip_special_tokens=True), ex.steps, ex.answer))
            fr_res.append(score_prediction(tok.decode(f_row, skip_special_tokens=True), ex.steps, ex.answer))

    recon_sum = summarize_results(recon_res)
    tf_sum = summarize_results(tf_res)
    fr_sum = summarize_results(fr_res)

    ceiling_step = recon_sum["step_exact_accuracy"]
    fr_step = fr_sum["step_exact_accuracy"]
    return {
        "compression_factor": c,
        "reconstruction_ceiling_lower_bound": recon_sum,
        "teacher_forced": tf_sum,
        "free_running": fr_sum,
        "error_decomposition": {
            "reconstruction_drop": max(0.0, 1.0 - ceiling_step),
            "generation_drop": max(0.0, ceiling_step - fr_step),
            "total_step_drop": max(0.0, 1.0 - fr_step),
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--colar-dir", default="/mnt/beegfs/bulk/mirror/jsz45/colar")
    p.add_argument("--ckpt", default="/mnt/beegfs/bulk/mirror/jsz45/colar/logs/colar/qsa-gsm/colar-final/checkpoints/colar_best.ckpt")
    p.add_argument("--hparams", default="/mnt/beegfs/bulk/mirror/jsz45/colar/logs/colar/qsa-gsm/colar-final/hparams.yaml")
    p.add_argument("--factors", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--probe-steps", type=int, default=4000)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="outputs/track_a_unified_probe")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    base_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    colar_model = load_colar_model(args.colar_dir, args.ckpt, args.hparams, device, base_dtype)
    tok = colar_model.tokenizer
    embed_layer = colar_model.embedding
    hidden_size = colar_model.llm.config.hidden_size
    emb_weight = embed_layer.weight
    vocab_size = getattr(embed_layer, "num_embeddings", None) or len(tok)

    splits = load_gsm8k_aug_splits(mode="cot", seed=args.seed)
    train_ds = CoLaRNewlineTraceDataset(splits["train"], tok, max_cot_len=192)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch_size,
        shuffle=True,
        collate_fn=make_probe_collate(tok.pad_token_id),
        drop_last=True,
    )

    all_reports = {}
    lines = [
        "=========================================================================================",
        " Track A Unified CoLaR Probe (4-Layer, Tied Embeddings, Newline Steps, Lower Bounds)",
        "=========================================================================================",
    ]

    for c in args.factors:
        probe = CoLaRProbeDecoder(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            d_probe=min(512, hidden_size * 2),
            max_tokens=224,
            n_layers=4,
            frozen_embed_weight=emb_weight,
        ).to(device)
        ckpt_file = out_dir / f"unified_probe_c{c}.pt"
        if ckpt_file.exists():
            probe.load_state_dict(torch.load(ckpt_file, map_location=device, weights_only=True))
            print(f"  [unified_probe c={c}] loaded {ckpt_file}", flush=True)
        else:
            opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.01)
            step = 0
            micro = 0
            opt.zero_grad(set_to_none=True)
            probe.train()
            while step < args.probe_steps:
                for batch in train_loader:
                    ids = batch["ids"].to(device)
                    mask = batch["mask"].to(device)
                    labels = batch["labels"].to(device)
                    with torch.no_grad():
                        tok_emb = embed_layer(ids)
                        gold_comp, _, _ = compress_embeddings_sqrt_mean(tok_emb, mask, ids, c=c, pad_id=tok.pad_token_id)

                    logits = probe(gold_comp, out_len=labels.shape[1])
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
                    (loss / args.grad_accum).backward()
                    micro += 1
                    if micro % args.grad_accum == 0:
                        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        step += 1
                        if step % 500 == 0 or step == 1:
                            print(f"  [unified_probe c={c}] step {step:4d}/{args.probe_steps} | loss={float(loss.detach()):.4f}", flush=True)
                        if step >= args.probe_steps:
                            break
            torch.save(probe.state_dict(), ckpt_file)

        res_c = evaluate_factor_c_unified(colar_model, probe, splits["test"], c=c, device=device, batch_size=8)
        all_reports[f"c={c}"] = res_c
        dec = res_c["error_decomposition"]
        ceil = res_c["reconstruction_ceiling_lower_bound"]["step_exact_accuracy"]
        tf = res_c["teacher_forced"]["step_exact_accuracy"]
        fr = res_c["free_running"]["step_exact_accuracy"]
        lines.append(
            f"c={c} | Recon Lower Bound={ceil*100:5.2f}% | TF Step={tf*100:5.2f}% | Free-Run Step={fr*100:5.2f}% "
            f"| Ratio(FR/Recon)={fr/max(1e-6, ceil):.3f} | Drop(Recon/Gen)={dec['reconstruction_drop']*100:5.2f}%/{dec['generation_drop']*100:5.2f}%"
        )

    lines.append("=========================================================================================")
    summary = "\n".join(lines) + "\n"
    print("\n" + summary, flush=True)
    (out_dir / "unified_probe_metrics.json").write_text(json.dumps(all_reports, indent=2))
    (out_dir / "unified_probe_summary.txt").write_text(summary)


if __name__ == "__main__":
    main()
