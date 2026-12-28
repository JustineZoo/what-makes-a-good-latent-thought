#!/usr/bin/env python3
"""Launcher for UNMODIFIED zhenyi4/codi (`2c23146`) train.py on our data/prontoqa/.

Does NOT modify /tmp/gt_audit/codi/train.py or src/model.py on disk.
Applies only minimal runtime compatibility shims (explicitly logged) for:
  1. Redirecting hardcoded `/home/ubuntu/coconut/data/prontoqa_train.json` -> `--train-json`.
  2. transformers 5.24.0 API renames (`tokenizer=` -> `processing_class=`, `torch_dtype=` -> `dtype=`,
     ignoring removed `save_state()` incompatibilities if any, logging exact shim activations).
  3. Injecting a read-only TrainerCallback to print per-log losses (loss/ce/distill/ref_ce/lr)
     and write a JSONL training log into `--out-dir`.
  4. Casting any FP16-loaded LoRA trainable params? Actually keeps upstream dtype behavior
     unless `--cast-trainable-fp32` is passed for V100 FP16 GradScaler safety.
"""
from __future__ import annotations

import argparse
import builtins
import json
import os
import runpy
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List


def make_path_redirect_open(orig_open: Callable[..., Any], target_src: str, target_dst: str) -> Callable[..., Any]:
    """Return an open() wrapper that redirects exact `target_src` path to `target_dst`."""
    norm_src = os.path.normpath(target_src)

    def _wrapped_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.path.normpath(os.fspath(file)) == norm_src:
            print(f"[r2c-shim] Redirecting open({file!r}) -> {target_dst!r}", flush=True)
            return orig_open(target_dst, *args, **kwargs)
        return orig_open(file, *args, **kwargs)

    return _wrapped_open


def map_trainer_kwargs(kwargs: Dict[str, Any], has_tokenizer_param: bool) -> Dict[str, Any]:
    out = dict(kwargs)
    if not has_tokenizer_param and "tokenizer" in out:
        tok = out.pop("tokenizer")
        out.setdefault("processing_class", tok)
    return out


def map_from_pretrained_kwargs(kwargs: Dict[str, Any], has_torch_dtype: bool) -> Dict[str, Any]:
    out = dict(kwargs)
    out.pop("resume_download", None)
    if not has_torch_dtype and "torch_dtype" in out:
        dt = out.pop("torch_dtype")
        out.setdefault("dtype", dt)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--codi-repo", default="/tmp/gt_audit/codi")
    p.add_argument("--train-json", required=True)
    p.add_argument("--val-json", default=None)
    p.add_argument("--loss-log-jsonl", required=True)
    p.add_argument("--eval-json-out", default=None)
    p.add_argument("--cast-trainable-fp32", action="store_true")
    p.add_argument("--use-safetensors-false-fix", action="store_true", default=True)
    p.add_argument("--stop-after-epochs", type=int, default=0, help="Optional hard cap (0=run full num_train_epochs)")
    p.add_argument("train_args", nargs=argparse.REMAINDER)
    args = p.parse_args()

    t_args = list(args.train_args)
    if t_args and t_args[0] == "--":
        t_args = t_args[1:]

    import inspect
    import torch
    import transformers

    codi_repo = str(Path(args.codi_repo).resolve())
    sys.path.insert(0, codi_repo)
    os.chdir(codi_repo)

    train_json = str(Path(args.train_json).resolve())
    loss_log_p = Path(args.loss_log_jsonl).resolve()
    loss_log_p.parent.mkdir(parents=True, exist_ok=True)
    if loss_log_p.exists():
        loss_log_p.unlink()

    # 1. Path redirect shim (keeps train.py unmodified)
    orig_open = builtins.open
    builtins.open = make_path_redirect_open(orig_open, "/home/ubuntu/coconut/data/prontoqa_train.json", train_json)

    # 2. AutoModel.from_pretrained torch_dtype -> dtype shim (transformers 5.x)
    orig_fp = transformers.AutoModelForCausalLM.from_pretrained.__func__
    has_td = "torch_dtype" in inspect.signature(transformers.AutoModelForCausalLM.from_pretrained).parameters

    @classmethod
    def _patched_fp(cls, *a, **kw):
        return orig_fp(cls, *a, **map_from_pretrained_kwargs(kw, has_td))

    if not has_td:
        print("[r2c-shim] Mapping AutoModelForCausalLM.from_pretrained torch_dtype -> dtype", flush=True)
        transformers.AutoModelForCausalLM.from_pretrained = _patched_fp

    # 3. Also shim Trainer.__init__ (tokenizer -> processing_class + loss logging callback + optional fp32 cast)
    orig_tr_init = transformers.Trainer.__init__
    has_tok = "tokenizer" in inspect.signature(orig_tr_init).parameters
    t0 = time.perf_counter()

    class _JsonlLogCallback(transformers.TrainerCallback):
        def on_log(self, tr_args, state, control, logs=None, **kw):
            if not logs:
                return
            rec = {"step": int(state.global_step), "epoch": float(state.epoch or 0.0), "elapsed_min": (time.perf_counter() - t0) / 60.0}
            for k, v in logs.items():
                if isinstance(v, (int, float)):
                    rec[k] = float(v)
                else:
                    rec[k] = v
            with orig_open(loss_log_p, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[r2c-log] {json.dumps(rec)}", flush=True)

        def on_epoch_end(self, tr_args, state, control, **kw):
            if args.stop_after_epochs > 0 and state.epoch is not None and state.epoch >= args.stop_after_epochs:
                print(f"[r2c-shim] Stopping after epoch {state.epoch}", flush=True)
                control.should_training_stop = True

    def _patched_tr_init(self, *a, **kw):
        kw = map_trainer_kwargs(kw, has_tok)
        cbs = list(kw.get("callbacks") or [])
        cbs.append(_JsonlLogCallback())
        kw["callbacks"] = cbs
        if args.cast_trainable_fp32 and "model" in kw and kw["model"] is not None:
            n_cast = 0
            for nm, prm in kw["model"].named_parameters():
                if prm.requires_grad and prm.dtype != torch.float32:
                    prm.data = prm.data.to(torch.float32)
                    n_cast += 1
            print(f"[r2c-shim] Cast {n_cast} trainable params to float32 for FP16 GradScaler", flush=True)
        # Note: upstream train.py passes save_safetensors=False and saves pytorch_model.bin.
        # Print trainable count & exact dtypes once.
        mdl = kw.get("model")
        if mdl is not None:
            dt_counts: Dict[str, int] = {}
            for prm in mdl.parameters():
                if prm.requires_grad:
                    dt_counts[str(prm.dtype)] = dt_counts.get(str(prm.dtype), 0) + 1
            print(f"[r2c-shim] Trainable param tensor dtypes: {dt_counts}", flush=True)
        orig_tr_init(self, *a, **kw)

    print(f"[r2c-shim] Running unmodified {codi_repo}/train.py with args={t_args}", flush=True)
    transformers.Trainer.__init__ = _patched_tr_init
    # Note: upstream train.py prints warning / might import Trainer directly (`from transformers import Trainer`),
    # which binds the class object itself, so patching Trainer.__init__ works even for `from transformers import Trainer`!

    # Fix transformers 5.x `self.tokenizer` / `processing_class` inside `CustomTrainer.log`: fine (uses super().log).
    sys.argv = [str(Path(codi_repo) / "train.py")] + t_args
    try:
        runpy.run_path(str(Path(codi_repo) / "train.py"), run_name="__main__")
    finally:
        builtins.open = orig_open


if __name__ == "__main__":
    main()
