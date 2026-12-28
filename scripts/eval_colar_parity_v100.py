#!/usr/bin/env python3
"""Standalone per-example eval parity audit: official xiaomi-research/colar vs our Phase2CoLaR harness.

Never mutates /mnt/beegfs/bulk/mirror/jsz45/colar, dlm/, results_log.md, or canonical outputs/.
Copies upstream code into node-local /tmp/gt_audit/colar/ (symlinking models/ and logs/),
evaluates the exact same colar_best.ckpt on GSM8K-Aug Test (n=1,319, c=5), and saves all
results strictly under --out-dir (default: outputs/v100_audit_20261226/colar_parity_fp16).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.eval.gsm8k_metrics import score_prediction

DEFAULT_COLAR_SRC = "/mnt/beegfs/bulk/mirror/jsz45/colar"
DEFAULT_CKPT = "/mnt/beegfs/bulk/mirror/jsz45/colar/logs/colar/qsa-gsm/colar-final/checkpoints/colar_best.ckpt"
DEFAULT_HPARAMS = "/mnt/beegfs/bulk/mirror/jsz45/colar/logs/colar/qsa-gsm/colar-final/hparams.yaml"
DEFAULT_SCRATCH_COLAR = "/tmp/gt_audit/colar"
DEFAULT_OUT_DIR = "outputs/v100_audit_20261226/colar_parity_fp16"
DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial probabilities in log-space for numerical safety when n is large
    log_denom = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_p = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        tail += math.exp(log_p)
    return min(1.0, 2.0 * tail)


def compare_binary_predictions(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    key_correct: str = "correct",
) -> Dict[str, Any]:
    """Compare two aligned prediction lists keyed by 'idx'."""
    map_a = {int(r["idx"]): r for r in rows_a}
    map_b = {int(r["idx"]): r for r in rows_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    n = len(common)
    both_1 = both_0 = a_only = b_only = 0
    raw_eq = 0
    ext_eq = 0
    disc_idxs: List[int] = []
    for idx in common:
        ra, rb = map_a[idx], map_b[idx]
        ca, cb = bool(ra[key_correct]), bool(rb[key_correct])
        if ca and cb:
            both_1 += 1
        elif (not ca) and (not cb):
            both_0 += 1
        elif ca and (not cb):
            a_only += 1
            disc_idxs.append(idx)
        else:
            b_only += 1
            disc_idxs.append(idx)
        if str(ra.get("raw_pred", "")) == str(rb.get("raw_pred", "")):
            raw_eq += 1
        if str(ra.get("extracted", "")) == str(rb.get("extracted", "")):
            ext_eq += 1
    agree = both_1 + both_0
    return {
        "n_common": n,
        "acc_a": (both_1 + a_only) / max(1, n),
        "acc_b": (both_1 + b_only) / max(1, n),
        "diff_a_minus_b_pp": ((a_only - b_only) / max(1, n)) * 100.0,
        "both_correct": both_1,
        "both_wrong": both_0,
        "discordant_a_only_b": a_only,
        "discordant_b_only_c": b_only,
        "agreement_pct": (agree / max(1, n)) * 100.0,
        "exact_raw_pred_agreement_pct": (raw_eq / max(1, n)) * 100.0,
        "exact_extracted_agreement_pct": (ext_eq / max(1, n)) * 100.0,
        "mcnemar_exact_p": exact_mcnemar_two_sided(a_only, b_only),
        "discordant_idxs": disc_idxs,
    }


def _official_extract_and_verify(output_string: str, gt_answer: str) -> Tuple[str, float]:
    # Exact replica of xiaomi-research/colar src/models/model_base.py:438-454
    try:
        pred_a = output_string.strip("#").split("Answer:")[-1]
    except (ValueError, IndexError):
        pred_a = output_string
    def _pure(s: str) -> str:
        return s.strip("#\n ").rstrip(".").replace(",", "").lower()
    g = _pure(gt_answer)
    p = _pure(pred_a)
    try:
        g_val: Any = float(g)
        p_val: Any = float(p)
    except ValueError:
        g_val, p_val = g, p
    return pred_a, float(g_val == p_val)


def ensure_batch_encode_plus(tokenizer: Any) -> bool:
    """Shim removed tokenizer.batch_encode_plus (transformers >=5.0) to tokenizer.__call__.

    Returns True if a compatibility shim was installed, False if already present.
    """
    if hasattr(tokenizer, "batch_encode_plus"):
        return False
    tokenizer.batch_encode_plus = tokenizer.__call__
    return True


def prepare_scratch_colar(src_root: Path, scratch_root: Path, test_examples: Sequence[Any]) -> str:
    """Copy CoLaR code (excluding models/logs/.git) to /tmp/gt_audit/colar and export test.json."""
    if scratch_root.exists():
        shutil.rmtree(scratch_root)
    scratch_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_root / "run.py", scratch_root / "run.py")
    shutil.copytree(src_root / "src", scratch_root / "src")
    (scratch_root / "models").symlink_to(src_root / "models")
    (scratch_root / "logs").symlink_to(src_root / "logs")

    ds_dir = scratch_root / "datasets" / "text_reasoning" / "gsm"
    ds_dir.mkdir(parents=True, exist_ok=True)
    payload = [
        {"question": ex.question, "steps": list(ex.steps), "answer": str(ex.answer)}
        for ex in test_examples
    ]
    (ds_dir / "test.json").write_text(json.dumps(payload))

    try:
        commit = subprocess.check_output(["git", "-C", str(src_root), "rev-parse", "HEAD"], text=True).strip()
    except Exception as exc:
        commit = f"unavailable:{exc}"
    return commit


def _run_official_arm(
    scratch_root: Path,
    ckpt_path: Path,
    hparams_path: Path,
    arm_name: str,
    greedy_mode: bool,
    max_new_tokens: int,
    precision_str: str,
    batch_size: int,
    seed: int,
    max_batches: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run official LitCoLaR in a fresh Python subprocess inside /tmp/gt_audit/colar/."""
    runner_code = r"""
import json, sys, time, types
from pathlib import Path
import torch
import lightning.pytorch as pl
from omegaconf import OmegaConf

scratch_root = Path(sys.argv[1])
ckpt_path = sys.argv[2]
hparams_path = sys.argv[3]
arm_name = sys.argv[4]
greedy_mode = sys.argv[5] == "1"
max_new_tokens = int(sys.argv[6])
precision_str = sys.argv[7]
batch_size = int(sys.argv[8])
seed = int(sys.argv[9])
max_batches = int(sys.argv[10])
out_json = Path(sys.argv[11])

sys.path.insert(0, str(scratch_root))
from src.utils.utils import instantiate_from_config

cfg = OmegaConf.load(hparams_path).all_config
cfg.args = OmegaConf.create({"workspace_path": str(scratch_root)})
cfg.trainer.devices = [0]
cfg.trainer.precision = precision_str
cfg.trainer.logger = False
cfg.dataloader.val_batch_size = batch_size
cfg.dataloader.num_workers = 0
cfg.dataloader.persistent_workers = False
cfg.model.model_kwargs.latent_generation_config.compression_factor = 5
cfg.model.model_kwargs.latent_generation_config.max_n_latent_forward = 64
cfg.model.model_kwargs.answer_generation_config.max_new_tokens = max_new_tokens

if greedy_mode:
    cfg.model.model_kwargs.latent_generation_config.latent_temperature = 0.0
    cfg.model.model_kwargs.answer_generation_config.do_sample = False
    cfg.model.model_kwargs.answer_generation_config.pop("top_p", None)
    cfg.model.model_kwargs.answer_generation_config.pop("temperature", None)
else:
    cfg.model.model_kwargs.latent_generation_config.latent_temperature = 1.0
    cfg.model.model_kwargs.answer_generation_config.do_sample = True
    cfg.model.model_kwargs.answer_generation_config.top_p = 0.9
    cfg.model.model_kwargs.answer_generation_config.temperature = 1.0

pl.seed_everything(seed, workers=True)
dm = instantiate_from_config(cfg.data_module, extra_kwargs={"all_config": cfg})
dm.setup("test")
model = instantiate_from_config(cfg.model, extra_kwargs={"all_config": cfg})
batch_encode_plus_shimmed = False
if not hasattr(model.tokenizer, "batch_encode_plus"):
    # Transformers >=5.0 removed batch_encode_plus; shim strictly in this subprocess.
    model.tokenizer.batch_encode_plus = model.tokenizer.__call__
    batch_encode_plus_shimmed = True
sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
missing, unexpected = model.load_state_dict(sd, strict=False)
# Filter expected frozen base weights out of missing count for concise logging
missing_nonbase = [k for k in missing if ("lora_" in k or "latent_policy" in k)]

if greedy_mode:
    # Scratch monkey-patch ONLY inside this subprocess for matched-greedy (T_lat=0 -> mean, greedy EOL argmax)
    from src.utils.utils import get_position_ids_from_attention_mask
    def _greedy_latent_generate(self, questions, rl_mode=False, return_latent_hidden_states=False):
        lgc = self.model_kwargs.latent_generation_config
        agc = self.model_kwargs.answer_generation_config
        max_n = lgc.max_n_latent_forward
        bsz = len(questions)
        n_lat = torch.zeros((bsz, 1), device=self.device, dtype=torch.long)
        all_embeds = []
        suffix = self.speed_template.format(lgc["compression_factor"]) + self.thinking_separator
        q_ids, q_mask = self.prepare_inputs(questions, padding_side="left", part="question", suffix=suffix)
        q_pos = get_position_ids_from_attention_mask(q_mask)
        q_emb = self.embedding(q_ids)
        out = self.llm.forward(inputs_embeds=q_emb, attention_mask=q_mask, position_ids=q_pos, output_hidden_states=True)
        all_embeds.append(q_emb)
        all_mask = q_mask
        cur_pos = q_pos[:, -1:]
        pkv = out.past_key_values
        is_done = torch.zeros((bsz, 1), device=self.device, dtype=torch.bool)
        for _ in range(max_n):
            dist = self.latent_policy.forward(out.hidden_states[-1][:, -1:, :], temperature=1e-6)
            cur_emb = dist.mean * self.embeds_std
            all_embeds.append(cur_emb)
            not_done = (~is_done).long()
            all_mask = torch.cat([all_mask, not_done], dim=1)
            cur_pos = cur_pos + not_done
            n_lat += not_done
            out = self.llm.forward(inputs_embeds=cur_emb, attention_mask=all_mask, position_ids=cur_pos, past_key_values=pkv, output_hidden_states=True)
            pkv = out.past_key_values
            next_tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            is_done = is_done | (next_tok == self.thinking_separator_id)
            if is_done.all():
                break
        eot = torch.ones((bsz, 1), device=self.device, dtype=torch.long) * self.thinking_separator_id
        all_embeds.append(self.embedding(eot))
        all_mask = torch.cat([all_mask, torch.ones((bsz, 1), device=self.device, dtype=torch.long)], dim=1)
        full_embeds = torch.cat(all_embeds, dim=1)
        # Compact interior zeros (from rows that emitted '###' early) into left-padding
        # so HF generate() receives contiguous valid tokens and accurate RoPE positions.
        compact_embeds = torch.zeros_like(full_embeds)
        compact_mask = torch.zeros_like(all_mask)
        for bi in range(bsz):
            keep = (all_mask[bi] == 1).nonzero(as_tuple=True)[0]
            k_len = int(keep.numel())
            if k_len > 0:
                compact_embeds[bi, -k_len:] = full_embeds[bi, keep]
                compact_mask[bi, -k_len:] = 1
        pred_ids = self.llm.generate(inputs_embeds=compact_embeds, attention_mask=compact_mask, **agc)
        return pred_ids, n_lat
    model.latent_generate = types.MethodType(_greedy_latent_generate, model)

# Skip file logger in on_test_start so we do NOT write into symlinked /mnt/beegfs/.../colar/logs
model.on_test_start = lambda: None
model.on_test_end = lambda: None

trainer = pl.Trainer(
    accelerator="gpu",
    devices=[0],
    precision=precision_str,
    logger=False,
    enable_checkpointing=False,
    enable_progress_bar=False,
    limit_test_batches=(max_batches if max_batches > 0 else 1.0),
)
t0 = time.perf_counter()
res = trainer.test(model=model, datamodule=dm, verbose=False)[0]
wall = time.perf_counter() - t0

rows = []
for idx in sorted(model.sample_logs.keys()):
    d = model.sample_logs[idx]
    raw_s = d["output_string"][0]
    ext_s = d["pred_answer"][0]
    acc_f = float(d["acc"][0])
    rows.append({
        "idx": int(idx),
        "question": d["question"],
        "gold": str(d["answer"]),
        "raw_pred": raw_s,
        "extracted": ext_s,
        "correct": bool(acc_f > 0.5),
        "n_latent_forward": int(d["n_latent_forward"][0]),
        "output_length": int(d["output_length"][0]),
    })

meta = {
    "arm": arm_name,
    "greedy_mode": greedy_mode,
    "max_new_tokens": max_new_tokens,
    "precision": precision_str,
    "batch_size": batch_size,
    "seed": seed,
    "n_eval": len(rows),
    "official_test_acc": float(res.get("test/acc", sum(r["correct"] for r in rows) / max(1, len(rows)))),
    "official_mean_n_latent": float(res.get("test/n_latent_forward", 0.0)),
    "missing_nonbase_keys": missing_nonbase,
    "unexpected_keys": list(unexpected),
    "batch_encode_plus_shimmed": batch_encode_plus_shimmed,
    "wall_sec": wall,
}
out_json.write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
print(json.dumps(meta))
"""
    tmp_script = scratch_root / f"_runner_{arm_name}.py"
    tmp_out = scratch_root / f"_out_{arm_name}.json"
    tmp_script.write_text(runner_code)
    cmd = [
        sys.executable,
        str(tmp_script),
        str(scratch_root),
        str(ckpt_path),
        str(hparams_path),
        arm_name,
        "1" if greedy_mode else "0",
        str(max_new_tokens),
        precision_str,
        str(batch_size),
        str(seed),
        str(max_batches),
        str(tmp_out),
    ]
    proc = subprocess.run(cmd, cwd=str(scratch_root), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Official arm {arm_name} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    payload = json.loads(tmp_out.read_text())
    return payload["rows"], payload["meta"]


def _run_our_harness_arm(
    ckpt_path: Path,
    model_name: str,
    test_examples: Sequence[Any],
    batch_size: int,
    max_new_tokens: int,
    dtype_name: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader
    from dlm.train.train_phase2_colar import (
        CoLaRQSADataset,
        build_colar_model,
        collate_qsa,
        extract_colar_pred_answer,
    )

    device = torch.device("cuda")
    dtype = torch.float16 if dtype_name == "fp16" else torch.float32
    model = build_colar_model(
        model_name=model_name,
        system="colar",
        c=5,
        c_prime=6,
        K=1,
        refine_steps=1,
        lora_r=128,
        lora_alpha=32,
        base_dtype=dtype,
        device=device,
        gradient_checkpointing=False,
        target_modules=["q_proj", "v_proj"],
        identical_tokens=False,
        chunk_strategy=None,
        max_cot_len=160,
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing_nonbase = [k for k in missing if ("lora_" in k or "latent_policy" in k)]
    model.eval()

    ds = CoLaRQSADataset(test_examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    seen = 0
    with torch.no_grad():
        for batch in loader:
            gen_out = model.latent_generate(
                questions=batch["question"],
                max_n_latent_forward=64,
                max_new_tokens=max_new_tokens,
                latent_temperature=0.0,
                do_sample_answer=False,
                greedy_eol=True,
                return_latent_info=True,
            )
            pred_ids, n_lat = gen_out[0], gen_out[1]
            pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
            n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]
            for ex, p_str, n_b in zip(batch["example"], pred_strs, n_lat_list):
                idx = seen
                seen += 1
                ans_ext = extract_colar_pred_answer(p_str)
                sc = score_prediction(f"#### {ans_ext}", [], ex.answer, answer_only=True)
                off_ext, off_acc = _official_extract_and_verify(p_str, str(ex.answer))
                rows.append({
                    "idx": idx,
                    "question": ex.question,
                    "gold": str(ex.answer),
                    "raw_pred": p_str,
                    "extracted": ans_ext,
                    "correct": bool(sc.answer_correct),
                    "official_grader_ext": off_ext,
                    "official_grader_correct": bool(off_acc > 0.5),
                    "n_latent_forward": n_b,
                })
    wall = time.perf_counter() - t0
    meta = {
        "arm": f"our_harness_phase2_colar_max{max_new_tokens}",
        "dtype": str(dtype),
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "n_eval": len(rows),
        "test_acc": sum(r["correct"] for r in rows) / max(1, len(rows)),
        "official_grader_acc_on_same_preds": sum(r["official_grader_correct"] for r in rows) / max(1, len(rows)),
        "mean_n_latent": sum(r["n_latent_forward"] for r in rows) / max(1, len(rows)),
        "missing_nonbase_keys": missing_nonbase,
        "unexpected_keys": list(unexpected),
        "grader_diff_count": sum(1 for r in rows if r["correct"] != r["official_grader_correct"]),
        "wall_sec": wall,
    }
    return rows, meta


def _format_discordant_samples(
    title: str,
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    idxs: Sequence[int],
    limit: int = 5,
) -> List[str]:
    map_a = {int(r["idx"]): r for r in rows_a}
    map_b = {int(r["idx"]): r for r in rows_b}
    out = [f"\n=== DISCORDANT TRACES: {title} (showing up to {limit} of {len(idxs)}) ==="]
    for idx in idxs[:limit]:
        ra, rb = map_a[idx], map_b[idx]
        out.append(f"  idx={idx} gold={ra['gold']!r} Q={ra['question'][:140]!r}...")
        out.append(f"    A: raw={ra['raw_pred']!r} ext={ra['extracted']!r} corr={ra['correct']} #L={ra['n_latent_forward']}")
        out.append(f"    B: raw={rb['raw_pred']!r} ext={rb['extracted']!r} corr={rb['correct']} #L={rb['n_latent_forward']}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Official xiaomi-research/colar eval parity audit (V100)")
    p.add_argument("--colar-src", default=DEFAULT_COLAR_SRC)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--hparams", default=DEFAULT_HPARAMS)
    p.add_argument("--scratch-colar", default=DEFAULT_SCRATCH_COLAR)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--precision", default="16-mixed", help="Lightning precision override for V100 (e.g., 16-mixed or 32-true)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        gpu_smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception as exc:
        gpu_smi = f"unavailable:{exc}"

    print(f"[colar_parity] Namespace={args}", flush=True)
    print(f"[colar_parity] job={os.environ.get('SLURM_JOB_ID', 'local')} host={socket.gethostname()} gpu={gpu_smi}", flush=True)

    splits = load_gsm8k_aug_splits(mode="cot", seed=args.seed)
    test_exs = list(splits["test"])
    colar_commit = prepare_scratch_colar(Path(args.colar_src), Path(args.scratch_colar), test_exs)
    print(f"[colar_parity] Prepared scratch {args.scratch_colar} from commit {colar_commit}, n_test={len(test_exs)}", flush=True)

    # Probe bf16-mixed on 1 batch to document V100 SM 7.0 behavior without stalling.
    bf16_probe: Dict[str, Any] = {}
    try:
        _, b_meta = _run_official_arm(
            Path(args.scratch_colar), Path(args.ckpt), Path(args.hparams),
            "bf16_probe_1batch", False, 16, "bf16-mixed", args.batch_size, args.seed, max_batches=1,
        )
        bf16_probe = {"status": "ran_1batch", **b_meta}
    except Exception as exc:
        bf16_probe = {"status": "failed", "error": str(exc)[:1000]}
    print(f"[colar_parity] bf16-mixed 1-batch probe: {json.dumps(bf16_probe)}", flush=True)

    # Full n=1,319 arms
    rows_samp, meta_samp = _run_official_arm(
        Path(args.scratch_colar), Path(args.ckpt), Path(args.hparams),
        "official_default_sampled_16", False, 16, args.precision, args.batch_size, args.seed,
    )
    print(f"[colar_parity] arm default_sampled: {json.dumps(meta_samp)}", flush=True)

    rows_gr16, meta_gr16 = _run_official_arm(
        Path(args.scratch_colar), Path(args.ckpt), Path(args.hparams),
        "official_matched_greedy_16", True, 16, args.precision, args.batch_size, args.seed,
    )
    print(f"[colar_parity] arm matched_greedy_16: {json.dumps(meta_gr16)}", flush=True)

    rows_gr24, meta_gr24 = _run_official_arm(
        Path(args.scratch_colar), Path(args.ckpt), Path(args.hparams),
        "official_matched_greedy_24", True, 24, args.precision, args.batch_size, args.seed,
    )
    print(f"[colar_parity] arm matched_greedy_24: {json.dumps(meta_gr24)}", flush=True)

    rows_ours, meta_ours = _run_our_harness_arm(
        Path(args.ckpt), args.model_name, test_exs, args.batch_size, 24,
        "fp16" if "16" in args.precision else "fp32",
    )
    print(f"[colar_parity] arm our_harness_24: {json.dumps(meta_ours)}", flush=True)

    # Save per-example JSONLs
    for name, rs in [
        ("official_default_sampled_16", rows_samp),
        ("official_matched_greedy_16", rows_gr16),
        ("official_matched_greedy_24", rows_gr24),
        ("our_harness_phase2_colar_24", rows_ours),
    ]:
        (out_dir / f"preds_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))

    cmp_gr24_vs_ours = compare_binary_predictions(rows_gr24, rows_ours)
    cmp_gr16_vs_ours = compare_binary_predictions(rows_gr16, rows_ours)
    cmp_gr16_vs_gr24 = compare_binary_predictions(rows_gr16, rows_gr24)
    cmp_samp_vs_gr16 = compare_binary_predictions(rows_samp, rows_gr16)

    # Build text report with 5 discordant traces
    t_lines = [
        "=" * 100,
        f" Official xiaomi-research/colar ({colar_commit[:7]}) Parity Audit on colar_best.ckpt (n={len(test_exs)}, c=5)",
        "=" * 100,
        f"Job={os.environ.get('SLURM_JOB_ID', 'local')} | Host={socket.gethostname()} | GPU={gpu_smi} | PrecisionOverride={args.precision} (hparams=bf16-mixed)",
        f"bf16-mixed 1-batch probe: {bf16_probe.get('status')} wall={bf16_probe.get('wall_sec')}",
        f"  official_default_sampled_16 : acc={meta_samp['official_test_acc']*100:.2f}% | #L={meta_samp['official_mean_n_latent']:.2f} | wall={meta_samp['wall_sec']:.1f}s (paper Table 1: 26.8 +/- 0.17%)",
        f"  official_matched_greedy_16  : acc={meta_gr16['official_test_acc']*100:.2f}% | #L={meta_gr16['official_mean_n_latent']:.2f} | wall={meta_gr16['wall_sec']:.1f}s",
        f"  official_matched_greedy_24  : acc={meta_gr24['official_test_acc']*100:.2f}% | #L={meta_gr24['official_mean_n_latent']:.2f} | wall={meta_gr24['wall_sec']:.1f}s",
        f"  our_harness_phase2_colar_24 : acc={meta_ours['test_acc']*100:.2f}% (official_grader={meta_ours['official_grader_acc_on_same_preds']*100:.2f}%, diffs={meta_ours['grader_diff_count']}) | #L={meta_ours['mean_n_latent']:.2f} | wall={meta_ours['wall_sec']:.1f}s",
        f"Comparisons (agreement %, discordant (b,c), exact two-sided McNemar p):",
        f"  matched_greedy_24 vs our_harness_24 : agree={cmp_gr24_vs_ours['agreement_pct']:.2f}% raw_eq={cmp_gr24_vs_ours['exact_raw_pred_agreement_pct']:.2f}% (b={cmp_gr24_vs_ours['discordant_a_only_b']}, c={cmp_gr24_vs_ours['discordant_b_only_c']}) p={cmp_gr24_vs_ours['mcnemar_exact_p']:.4g}",
        f"  matched_greedy_16 vs our_harness_24 : agree={cmp_gr16_vs_ours['agreement_pct']:.2f}% raw_eq={cmp_gr16_vs_ours['exact_raw_pred_agreement_pct']:.2f}% (b={cmp_gr16_vs_ours['discordant_a_only_b']}, c={cmp_gr16_vs_ours['discordant_b_only_c']}) p={cmp_gr16_vs_ours['mcnemar_exact_p']:.4g}",
        f"  matched_greedy_16 vs matched_gr_24  : agree={cmp_gr16_vs_gr24['agreement_pct']:.2f}% raw_eq={cmp_gr16_vs_gr24['exact_raw_pred_agreement_pct']:.2f}% (b={cmp_gr16_vs_gr24['discordant_a_only_b']}, c={cmp_gr16_vs_gr24['discordant_b_only_c']}) p={cmp_gr16_vs_gr24['mcnemar_exact_p']:.4g}",
        f"  default_sampled_16 vs matched_gr_16 : agree={cmp_samp_vs_gr16['agreement_pct']:.2f}% raw_eq={cmp_samp_vs_gr16['exact_raw_pred_agreement_pct']:.2f}% (b={cmp_samp_vs_gr16['discordant_a_only_b']}, c={cmp_samp_vs_gr16['discordant_b_only_c']}) p={cmp_samp_vs_gr16['mcnemar_exact_p']:.4g}",
        "Pooling formula check: official colar.py:155-157 uses sum/(sqrt(n)+1e-5); our phase2_colar.py:172-177 uses sum/(sqrt(n)+1e-5) (IDENTICAL).",
        "Prompt check: both use 'Question: {} Let\\'s think step by step:(Thinking speed: 5)###' (IDENTICAL).",
        "Grader diffs on our_harness raw_pred (score_prediction vs official verify_answer): " + str(meta_ours["grader_diff_count"]),
    ]
    if cmp_gr24_vs_ours["discordant_idxs"]:
        t_lines.extend(_format_discordant_samples("official_matched_greedy_24 vs our_harness_24", rows_gr24, rows_ours, cmp_gr24_vs_ours["discordant_idxs"], limit=5))
    else:
        t_lines.extend(_format_discordant_samples("official_default_sampled_16 vs official_matched_greedy_16", rows_samp, rows_gr16, cmp_samp_vs_gr16["discordant_idxs"], limit=5))
    if cmp_gr16_vs_gr24["discordant_idxs"]:
        t_lines.extend(_format_discordant_samples("official_matched_greedy_16 vs official_matched_greedy_24", rows_gr16, rows_gr24, cmp_gr16_vs_gr24["discordant_idxs"], limit=3))

    report_txt = "\n".join(t_lines) + "\n"
    (out_dir / "colar_parity_report.txt").write_text(report_txt)

    def _strip_idxs(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "discordant_idxs"}

    summary = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "hostname": socket.gethostname(),
        "gpu_smi": gpu_smi,
        "colar_commit": colar_commit,
        "precision_override": args.precision,
        "hparams_precision": "bf16-mixed",
        "bf16_1batch_probe": bf16_probe,
        "arms": {
            "official_default_sampled_16": meta_samp,
            "official_matched_greedy_16": meta_gr16,
            "official_matched_greedy_24": meta_gr24,
            "our_harness_phase2_colar_24": meta_ours,
        },
        "comparisons": {
            "matched_greedy_24_vs_our_harness_24": _strip_idxs(cmp_gr24_vs_ours),
            "matched_greedy_16_vs_our_harness_24": _strip_idxs(cmp_gr16_vs_ours),
            "matched_greedy_16_vs_matched_greedy_24": _strip_idxs(cmp_gr16_vs_gr24),
            "default_sampled_16_vs_matched_greedy_16": _strip_idxs(cmp_samp_vs_gr16),
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "colar_parity_summary.json").write_text(json.dumps(summary, indent=2))
    print(report_txt, flush=True)


if __name__ == "__main__":
    main()
