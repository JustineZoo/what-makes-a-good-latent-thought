"""Track 2 (Wave 1): Scheduled Sampling + '###' Stop-Horizon Calibration fine-tune."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dlm.data.chunking import build_codec_chunks
from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.ood_math import load_ood_math_split, load_optional_gsm_symbolic
from dlm.eval.eval_phase2_suite import benchmark_bs1_latency
from dlm.eval.gsm8k_metrics import score_prediction
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.phase2_colar import get_position_ids_from_attention_mask
from dlm.train.train_colar_codec_gen import (
    CodecCoLaRDataset,
    evaluate_codec_colar_gen,
    load_frozen_codec,
)
from dlm.train.train_phase2_colar import collate_qsa, extract_colar_pred_answer


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def validate_distinct_out_dir(init_dir: Path, out_dir: Path) -> None:
    """Enforce that fine-tuning outputs never overwrite or nest inside init_dir."""
    r_init = init_dir.resolve()
    r_out = out_dir.resolve()
    if r_out == r_init:
        raise AssertionError(f"Safety lock violated: out_dir ({r_out}) must differ from init_dir ({r_init})")
    if r_init in r_out.parents or r_out in r_init.parents:
        raise AssertionError(f"Safety lock violated: out_dir ({r_out}) and init_dir ({r_init}) cannot be nested")


def linear_ss_prob(update_step: int, total_updates: int, p_start: float = 0.0, p_end: float = 0.5) -> float:
    """Linear scheduled sampling ramp p_ss from p_start to p_end."""
    if total_updates <= 1:
        return float(p_end)
    frac = min(1.0, max(0.0, float(update_step) / float(total_updates)))
    return float(p_start + (p_end - p_start) * frac)


def compute_sched_stop_loss(
    model: CodecTargetCoLaR,
    questions: List[str],
    steps_list: List[str],
    answers: List[str],
    p_ss: float = 0.0,
    stop_weight: float = 2.5,
    prompts: Optional[List[str]] = None,
    step_lists: Optional[List[List[str]]] = None,
    rng: Optional[random.Random] = None,
) -> Dict[str, torch.Tensor]:
    """Forward pass with single-step teacher-forced scheduled-sampling prefix mixing and weighted '###' loss.

    Note: replaces latent inputs using single-step TF predictions (not full multi-step autoregressive rollouts).
    """
    emb_layer = model.llm.get_input_embeddings()
    dtype = emb_layer.weight.dtype
    device = emb_layer.weight.device

    q_texts = [f"{model.question_template.format(q)}{model.speed_template.format(model.R)}" for q in questions]
    q_ids, q_mask = model._prepare_texts(q_texts, padding_side="left")
    q_embeds = emb_layer(q_ids)

    eos_str = model.tokenizer.eos_token or ""
    a_texts = [f"{model.thinking_separator}{model.answer_template.format(a)}{eos_str}" for a in answers]
    a_ids, a_mask = model._prepare_texts(a_texts, padding_side="right")
    a_embeds = emb_layer(a_ids)

    steps_embeds, steps_mask, steps_labels, z_targets = model._encode_steps_with_frozen_codec(
        steps_list,
        sep_embed=a_embeds[:, 0:1, :],
        rng=rng,
        questions=questions,
        prompts=prompts,
        step_lists=step_lists,
    )

    B = len(questions)
    L_q = q_embeds.shape[1]
    L_s = steps_embeds.shape[1]

    n_replaced = 0
    n_latent_slots = 0
    if p_ss > 0.0 and L_s > 1:
        was_training = model.llm.training
        model.llm.eval()
        with torch.no_grad():
            qs_embeds = torch.cat([q_embeds, steps_embeds], dim=1)
            qs_mask = torch.cat([q_mask, steps_mask], dim=1)
            qs_pos = get_position_ids_from_attention_mask(qs_mask)
            tf_out = model.llm(
                inputs_embeds=qs_embeds,
                attention_mask=qs_mask,
                position_ids=qs_pos,
                use_cache=False,
                output_hidden_states=True,
            )
            h_pred = tf_out.hidden_states[-1][:, L_q : L_q + L_s, :].float()
            z_hat = model.latent_policy(h_pred).rsample()  # z_hat[:, p] predicts chunk p+1
        model.llm.train(was_training)

        z_hat_shifted = torch.zeros_like(z_hat)
        z_hat_shifted[:, 1:, :] = z_hat[:, :-1, :]

        replace_mask = torch.zeros((B, L_s), device=device, dtype=torch.bool)
        for b in range(B):
            valid_idx = (steps_mask[b] == 1).nonzero(as_tuple=True)[0]
            if valid_idx.numel() > 1:
                lat_pos = valid_idx[1:]  # exclude Chunk 0 ('###')
                n_latent_slots += int(lat_pos.numel())
                drawn = torch.rand(lat_pos.numel(), device=device) < float(p_ss)
                if drawn.any():
                    replace_mask[b, lat_pos[drawn]] = True
                    n_replaced += int(drawn.sum().item())

        if replace_mask.any():
            if model.residual_colar:
                pred_embeds = (z_hat_shifted.detach() * model.embeds_std).to(dtype)
            else:
                proj_dtype = model.codec_in_proj.weight.dtype
                pred_embeds = model.codec_in_proj(z_hat_shifted.detach().to(proj_dtype)).to(dtype)
            steps_embeds = torch.where(replace_mask.unsqueeze(-1), pred_embeds, steps_embeds)

    inputs_embeds = torch.cat([q_embeds, steps_embeds, a_embeds], dim=1)
    if model.training and not inputs_embeds.requires_grad:
        inputs_embeds = inputs_embeds.requires_grad_(True)
    attention_mask = torch.cat([q_mask, steps_mask, a_mask], dim=1)
    position_ids = get_position_ids_from_attention_mask(attention_mask)

    labels = torch.cat([q_ids, steps_labels, a_ids], dim=1)
    labels[labels == model.tokenizer.pad_token_id] = -100
    labels[:, :L_q] = -100

    outputs = model.llm(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        output_hidden_states=True,
    )
    logits = outputs.logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    vocab_size = shift_logits.shape[-1]

    token_ce = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(B, -1)

    weights = (shift_labels != -100).float()
    term_col = L_q + L_s - 1  # logit at final CoT latent predicts a_ids[:, 0] == '###'
    term_mask = shift_labels[:, term_col] == model.thinking_separator_id
    if term_mask.any():
        weights[term_mask, term_col] = float(stop_weight)

    ce_loss = (token_ce * weights).sum() / weights.sum().clamp(min=1.0)
    term_ce = token_ce[:, term_col].detach().mean()

    steps_hidden = outputs.hidden_states[-1][:, L_q : L_q + L_s, :].float()
    dists = model.latent_policy(steps_hidden)
    pred_z = dists.rsample()
    lat_mse = F.mse_loss(pred_z, z_targets.detach(), reduction="none").mean(dim=-1)
    entropy = dists.entropy().mean(dim=-1)

    mask_f = steps_mask.float().clamp(min=0.0)
    denom = mask_f.sum().clamp(min=1.0)
    embed_modeling_loss = (lat_mse * mask_f).sum() / denom
    entropy_mean = (entropy * mask_f).sum() / denom

    total_loss = (
        model.ce_weight * ce_loss
        + model.embed_modeling_weight * embed_modeling_loss
        + model.entropy_weight * entropy_mean
    )
    return {
        "total_loss": total_loss,
        "ce_loss": ce_loss.detach(),
        "term_ce_loss": term_ce,
        "embed_modeling_loss": embed_modeling_loss.detach(),
        "entropy": entropy_mean.detach(),
        "n_tokens": attention_mask.sum().detach(),
        "n_replaced": torch.tensor(n_replaced, device=device, dtype=torch.long),
        "n_latent_slots": torch.tensor(n_latent_slots, device=device, dtype=torch.long),
    }


@torch.no_grad()
def evaluate_stop_horizon_breakdown(
    model: CodecTargetCoLaR,
    examples: Sequence[object],
    batch_size: int = 32,
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
) -> Dict[str, object]:
    """Evaluate exact/early/late '#L_pred vs #L_gold' stop-horizon breakdown on GSM8K-Aug test."""
    model.eval()
    ds = CodecCoLaRDataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    c_expr = int(getattr(model.codec.cfg, "c_expr", 12))
    c_res = int(getattr(model.codec.cfg, "c_res", 4))
    strategy = getattr(model.codec.cfg, "chunk_strategy", "compute_aware")
    max_cot_len = int(model.codec.cfg.max_cot_len)

    records: List[Dict[str, object]] = []
    for batch in loader:
        pred_ids, n_lat, _, _ = model.latent_generate(
            questions=batch["question"],
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=0.0,
            do_sample_answer=False,
            greedy_eol=True,
            return_latent_info=True,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]
        for b, ex in enumerate(batch["example"]):
            gold_chunks = build_codec_chunks(
                ex.steps,
                model.codec_tokenizer,
                strategy=strategy,
                R=model.R,
                c_expr=c_expr,
                c_res=c_res,
                max_cot_len=max_cot_len,
            )
            n_gold = len(gold_chunks)
            n_pred = n_lat_list[b]
            ans_extracted = extract_colar_pred_answer(pred_strs[b])
            res = score_prediction(f"#### {ans_extracted}", ex.steps, ex.answer, answer_only=True)
            records.append(
                {
                    "n_gold": n_gold,
                    "n_pred": n_pred,
                    "delta": n_pred - n_gold,
                    "hit_cap": n_pred >= max_n_latent_forward,
                    "e2e_correct": bool(res.answer_correct),
                }
            )

    n = max(1, len(records))
    exact = [r for r in records if r["n_pred"] == r["n_gold"]]
    early = [r for r in records if r["n_pred"] < r["n_gold"]]
    late = [r for r in records if r["n_pred"] > r["n_gold"]]
    cap = [r for r in records if r["hit_cap"]]

    def _acc(sub: Sequence[Dict[str, object]]) -> Optional[float]:
        return (sum(1 for r in sub if r["e2e_correct"]) / len(sub)) if sub else None

    return {
        "n": len(records),
        "exact_count": len(exact),
        "exact_rate": len(exact) / n,
        "exact_e2e_acc": _acc(exact),
        "early_count": len(early),
        "early_rate": len(early) / n,
        "early_e2e_acc": _acc(early),
        "late_count": len(late),
        "late_rate": len(late) / n,
        "late_e2e_acc": _acc(late),
        "hit_max_cap_count": len(cap),
        "hit_max_cap_rate": len(cap) / n,
        "mean_n_gold": sum(r["n_gold"] for r in records) / n,
        "mean_n_pred": sum(r["n_pred"] for r in records) / n,
        "mean_delta": sum(r["delta"] for r in records) / n,
        "mean_abs_delta": sum(abs(r["delta"]) for r in records) / n,
    }


def format_sched_stop_report(report: Dict[str, object]) -> str:
    g = report["gsm8k_test"]
    dec = g.get("decodability", {})
    tf = g.get("teacher_forced_trace", {})
    fr = g.get("codec_decoded_trace", {})
    sh = report["stop_horizon"]
    ood = report["ood"]
    eff = report.get("efficiency_bs1", {})

    def _pct(v):
        return f"{v*100:.2f}%" if v is not None else "N/A"

    gsm_sym_seg = (
        f" | GSM-Symbolic={ood['gsm_symbolic']['answer_accuracy']*100:.2f}%"
        if "gsm_symbolic" in ood
        else ""
    )
    lines = [
        "=========================================================================================",
        f" Track 2: Scheduled Sampling ({report['ss_start']}->{report['ss_end']}) + Stop Weight ({report['stop_weight']}x)",
        f" Init={report['init_dir']} -> Out={report['out_dir']} | Epochs={report['epochs']} | Updates={report['updates']}",
        "=========================================================================================",
        f"GSM8K Test E2E Ans : {g['answer_accuracy']*100:.2f}% | #L={g['mean_n_latent_forward']:.2f} | KV={g['mean_kv_tokens']:.1f} tok / {g['mean_kv_kb']:.1f} KB | Lat(batch)={g['ms_per_sample']:.1f} ms/ex",
        f"GSM8K Trace Steps  : TF Step={_pct(tf.get('step_exact_accuracy'))} | FR Step={_pct(fr.get('step_exact_accuracy'))} | StepFullDecod={_pct(dec.get('full_step_decodability'))} | ProbAllSteps={_pct(dec.get('problem_full_step_decodability'))} | ValidStep={_pct(dec.get('valid_step_rate'))}",
        f"Stop-Horizon (#L)  : Exact={sh['exact_rate']*100:.2f}% ({sh['exact_count']}/{sh['n']}, E2E={_pct(sh['exact_e2e_acc'])}) | Early={sh['early_rate']*100:.2f}% ({sh['early_count']}, E2E={_pct(sh['early_e2e_acc'])}) | Late={sh['late_rate']*100:.2f}% ({sh['late_count']}, E2E={_pct(sh['late_e2e_acc'])}) | Cap={sh['hit_max_cap_rate']*100:.2f}% | mean_abs_delta={sh['mean_abs_delta']:.2f}",
        f"OOD Math E2E Ans   : SVAMP={ood['svamp']['answer_accuracy']*100:.2f}% | GSM-Hard={ood['gsm_hard']['answer_accuracy']*100:.2f}% | MultiArith={ood['multiarith']['answer_accuracy']*100:.2f}%{gsm_sym_seg}",
    ]
    if eff:
        lines.append(
            f"bs=1 Telemetry     : ms/ex={eff['ms_per_sample']:.1f} | #L={eff['mean_steps']:.2f} | KV={eff['mean_kv_tokens']:.1f} tok / {eff['mean_kv_kb']:.1f} KB | VRAM={eff['peak_vram_mb']:.1f} MB"
        )
    lines.append("=========================================================================================")
    return "\n".join(lines) + "\n"


def build_argparser():
    p = argparse.ArgumentParser(description="Track 2: Scheduled Sampling + '###' Stop-Horizon Calibration")
    p.add_argument("--init-dir", default="outputs/m3_route_b_10ep_s0")
    p.add_argument("--out-dir", default="outputs/sched_stop_rb_s0")
    p.add_argument("--model-name", default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ss-start", type=float, default=0.0)
    p.add_argument("--ss-end", type=float, default=0.5)
    p.add_argument("--stop-weight", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--skip-bs1", action="store_true")
    p.add_argument("--gsm-symbolic-path", default=None, help="Optional local GSM-Symbolic main/test.jsonl path")
    p.add_argument("--out-json", default="outputs/route_b_sched_stop_s0.json")
    p.add_argument("--out-txt", default="outputs/route_b_sched_stop_s0.txt")
    return p


def main(argv=None):
    args = build_argparser().parse_args(argv)
    init_dir = Path(args.init_dir)
    out_dir = Path(args.out_dir)
    assert os.path.realpath(str(out_dir)) != os.path.realpath(str(init_dir)), (
        f"Safety lock violated: out_dir ({out_dir}) must differ from init_dir ({init_dir})"
    )
    validate_distinct_out_dir(init_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_dtype = amp_dtype if device.type == "cuda" else torch.float32

    ck = torch.load(init_dir / "colar_codec_gen_final.pt", map_location="cpu", weights_only=False)
    init_cfg = ck["cfg"]

    codec = load_frozen_codec(
        init_cfg["codec_ckpt"],
        device,
        base_dtype,
        model_name_override=args.model_name,
    )
    codec_tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if codec_tokenizer.pad_token is None:
        codec_tokenizer.pad_token = codec_tokenizer.eos_token

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    base_llm = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=base_dtype)
    base_llm.resize_token_embeddings(len(tokenizer))
    base_llm.config.use_cache = False
    base_llm.generation_config.pad_token_id = tokenizer.pad_token_id
    base_llm.generation_config.eos_token_id = tokenizer.eos_token_id

    mods = [
        m.strip()
        for m in str(init_cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")).split(",")
        if m.strip()
    ]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(init_cfg["lora_r"]),
        lora_alpha=int(init_cfg["lora_alpha"]),
        lora_dropout=0.05,
        target_modules=mods,
    )
    llm = get_peft_model(base_llm, lora_cfg)
    max_lat_fwd = int(init_cfg.get("max_n_latent_forward", 64))
    max_q_len = int(init_cfg.get("max_q_len", 512))

    model = CodecTargetCoLaR(
        llm=llm,
        tokenizer=tokenizer,
        codec=codec,
        codec_tokenizer=codec_tokenizer,
        max_cot_len=codec.cfg.max_cot_len,
        max_q_len=max_q_len,
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)

    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    if not args.no_grad_ckpt:
        llm.enable_input_require_grads()
        llm.gradient_checkpointing_enable()

    splits = load_gsm8k_aug_splits(mode="cot", seed=args.seed)
    train_ds = CodecCoLaRDataset(splits["train"])
    loader = DataLoader(train_ds, batch_size=args.micro_batch_size, shuffle=True, collate_fn=collate_qsa, drop_last=True)

    grad_accum = max(1, args.batch_size // args.micro_batch_size)
    total_updates = math.ceil(len(loader) / grad_accum) * args.epochs

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    print("=================================================================")
    print(f" Track 2: Sched-Sampling ({args.ss_start}->{args.ss_end}) + Stop-Horizon ({args.stop_weight}x)")
    print(f" Init={init_dir} -> Out={out_dir} | Updates={total_updates} | Micro={args.micro_batch_size} | Eff={args.batch_size}")
    print("=================================================================", flush=True)

    update_step, log_window, tokens_seen = 0, 0, 0
    run_loss, run_ce, run_term, run_lat = 0.0, 0.0, 0.0, 0.0
    rep_cnt, slot_cnt = 0, 0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    model.train()

    for epoch in range(1, args.epochs + 1):
        for micro_idx, batch in enumerate(loader, start=1):
            p_ss = linear_ss_prob(update_step, total_updates, args.ss_start, args.ss_end)
            prompts = [ex.prompt for ex in batch["example"]]
            step_lists = [ex.steps for ex in batch["example"]]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss_dict = compute_sched_stop_loss(
                    model,
                    batch["question"],
                    batch["steps"],
                    batch["answer"],
                    p_ss=p_ss,
                    stop_weight=args.stop_weight,
                    prompts=prompts,
                    step_lists=step_lists,
                )
                loss = loss_dict["total_loss"] / grad_accum

            scaler.scale(loss).backward()
            tokens_seen += int(loss_dict["n_tokens"])
            rep_cnt += int(loss_dict["n_replaced"])
            slot_cnt += int(loss_dict["n_latent_slots"])
            run_loss += float(loss.detach())
            run_ce += float(loss_dict["ce_loss"]) / grad_accum
            run_term += float(loss_dict["term_ce_loss"]) / grad_accum
            run_lat += float(loss_dict["embed_modeling_loss"]) / grad_accum

            if micro_idx % grad_accum == 0 or micro_idx == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                update_step += 1
                log_window += 1

                if update_step % args.log_every == 0 or update_step == 1 or update_step == total_updates:
                    denom = max(1, log_window)
                    rep_rate = (rep_cnt / slot_cnt) if slot_cnt > 0 else 0.0
                    print(
                        f"  [sched_stop] upd {update_step:4d}/{total_updates} | p_ss={p_ss:.3f} (rep={rep_rate:.3f}) "
                        f"| loss={run_loss/denom:.4f} (ce={run_ce/denom:.4f}, term={run_term/denom:.4f}, lat={run_lat/denom:.4f}) "
                        f"| {(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                    run_loss, run_ce, run_term, run_lat, log_window = 0.0, 0.0, 0.0, 0.0, 0
                    rep_cnt, slot_cnt = 0, 0

        val_res = evaluate_codec_colar_gen(
            model, splits["validation"], batch_size=args.eval_batch_size, max_n_latent_forward=max_lat_fwd
        )
        print(
            f"  [epoch {epoch}] Val (n={val_res['n']}): E2E Ans={val_res['answer_accuracy']*100:.2f}% "
            f"| CodecStep={val_res['codec_decoded_trace']['step_exact_accuracy']*100:.2f}% | #L={val_res['mean_n_latent_forward']:.2f}",
            flush=True,
        )

    saved_cfg = dict(init_cfg)
    saved_cfg.update(
        {
            "init_dir": str(init_dir),
            "out_dir": str(out_dir),
            "epochs": args.epochs,
            "ss_start": args.ss_start,
            "ss_end": args.ss_end,
            "stop_weight": args.stop_weight,
            "lr": args.lr,
            "seed": args.seed,
        }
    )
    torch.save(
        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_names}, "cfg": saved_cfg},
        out_dir / "colar_codec_gen_final.pt",
    )

    test_res = evaluate_codec_colar_gen(
        model,
        splits["test"],
        batch_size=args.eval_batch_size,
        max_n_latent_forward=max_lat_fwd,
        eval_teacher_forced=True,
    )
    test_res["updates"] = update_step
    test_res["batch_size"] = args.batch_size
    test_res["tokens_seen"] = tokens_seen
    _atomic_write_text(out_dir / "metrics_gsm8k.json", json.dumps(test_res, indent=2))

    stop_horizon = evaluate_stop_horizon_breakdown(
        model,
        splits["test"],
        batch_size=args.eval_batch_size,
        max_n_latent_forward=max_lat_fwd,
    )

    ood_res: Dict[str, object] = {}
    for ds_name in ["svamp", "gsm_hard", "multiarith"]:
        ood_res[ds_name] = evaluate_codec_colar_gen(
            model,
            load_ood_math_split(ds_name),
            batch_size=args.eval_batch_size,
            max_n_latent_forward=max_lat_fwd,
        )
    try:
        ood_res["gsm_symbolic"] = evaluate_codec_colar_gen(
            model,
            load_optional_gsm_symbolic(local_path=args.gsm_symbolic_path),
            batch_size=args.eval_batch_size,
            max_n_latent_forward=max_lat_fwd,
        )
    except Exception as e:
        print(f"Warning: GSM-Symbolic evaluation skipped due to {e}")
    _atomic_write_text(out_dir / "metrics_ood.json", json.dumps(ood_res, indent=2))

    eff_bs1: Dict[str, object] = {}
    if not args.skip_bs1:
        eff_bs1 = benchmark_bs1_latency(
            model, splits["test"][:200], is_mtp=False, max_n_latent_forward=max_lat_fwd
        )
        _atomic_write_text(out_dir / "efficiency_bs1.json", json.dumps(eff_bs1, indent=2))

    report = {
        "init_dir": str(init_dir),
        "out_dir": str(out_dir),
        "epochs": args.epochs,
        "updates": update_step,
        "tokens_seen": tokens_seen,
        "ss_start": args.ss_start,
        "ss_end": args.ss_end,
        "stop_weight": args.stop_weight,
        "gsm8k_test": test_res,
        "stop_horizon": stop_horizon,
        "ood": ood_res,
        "efficiency_bs1": eff_bs1,
    }
    txt = format_sched_stop_report(report)
    _atomic_write_text(out_dir / "summary.txt", txt)
    _atomic_write_text(Path(args.out_json), json.dumps(report, indent=2))
    _atomic_write_text(Path(args.out_txt), txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
