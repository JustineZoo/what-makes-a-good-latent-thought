"""Shared epoch-boundary checkpoint/resume and wall-clock slice helpers for M3 runs."""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch


def should_skip_completed(out_dir: Path, marker_files: Tuple[str, ...] = ("summary.txt",)) -> bool:
    """Return True when all final marker files already exist (for chained resume slices)."""
    return all((out_dir / name).exists() for name in marker_files)


def time_budget_exceeded(wall_t0: float, max_run_minutes: float) -> bool:
    """Return True if elapsed wall time reached `max_run_minutes` (> 0)."""
    return max_run_minutes > 0.0 and (time.time() - wall_t0) >= max_run_minutes * 60.0


def save_epoch_resume(
    path: Path,
    model: torch.nn.Module,
    trainable_names: set[str],
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    update_step: int,
    tokens_seen: int,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    """Atomically write resumable training state after finishing an epoch."""
    payload = {
        "epoch": epoch,
        "update_step": update_step,
        "tokens_seen": tokens_seen,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_names},
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "py_rng": random.getstate(),
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_epoch_resume(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
) -> Tuple[int, int, int, Dict[str, object]]:
    """Restore model, optimizer, scaler, and RNG from `path` if it exists; return `(start_epoch, update_step, tokens_seen, extra)`."""
    if not path.exists():
        return 1, 0, 0, {}
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    optimizer.load_state_dict(ckpt["optimizer"])
    saved_scaler = ckpt.get("scaler")
    if scaler is not None and scaler.is_enabled() and saved_scaler:
        scaler.load_state_dict(saved_scaler)
    if ckpt.get("torch_rng") is not None:
        torch.set_rng_state(ckpt["torch_rng"])
    if torch.cuda.is_available() and ckpt.get("cuda_rng") is not None:
        cuda_states = ckpt["cuda_rng"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif len(cuda_states) > 0:
            torch.cuda.set_rng_state(cuda_states[0])
    if ckpt.get("py_rng") is not None:
        random.setstate(ckpt["py_rng"])
    start_epoch = int(ckpt["epoch"]) + 1
    update_step = int(ckpt.get("update_step", 0))
    tokens_seen = int(ckpt.get("tokens_seen", 0))
    extra = dict(ckpt.get("extra", {}))
    print(f"[resume] Restored {path} -> continuing at epoch {start_epoch} (update_step={update_step})", flush=True)
    return start_epoch, update_step, tokens_seen, extra
