"""Tests for epoch-boundary checkpoint/resume across mixed scaler modes."""
from pathlib import Path
import torch
import torch.nn as nn

from dlm.train.resume_utils import load_epoch_resume, save_epoch_resume


class _FakeEnabledScaler:
    """Mimic an enabled CUDA GradScaler on CPU-only test runners."""

    def __init__(self) -> None:
        self.loaded = False

    def is_enabled(self) -> bool:
        return True

    def load_state_dict(self, state_dict: dict) -> None:
        if not state_dict:
            raise RuntimeError("empty state dict")
        self.loaded = True


def test_load_epoch_resume_handles_disabled_to_enabled_scaler(tmp_path: Path) -> None:
    """Resuming a bf16/disabled-scaler checkpoint ({}) onto an enabled GradScaler must not raise."""
    model = nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    disabled_scaler = torch.amp.GradScaler("cuda", enabled=False)
    ckpt_path = tmp_path / "resume_latest.pt"

    save_epoch_resume(
        ckpt_path,
        model,
        {n for n, _ in model.named_parameters()},
        opt,
        disabled_scaler,
        epoch=2,
        update_step=150,
        tokens_seen=1234,
        extra={"epoch_history": [{"epoch": 2}]},
    )

    model2 = nn.Linear(4, 2)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    fake_enabled = _FakeEnabledScaler()
    start_ep, upd, toks, extra = load_epoch_resume(ckpt_path, model2, opt2, fake_enabled)  # type: ignore[arg-type]

    assert start_ep == 3
    assert upd == 150
    assert toks == 1234
    assert extra == {"epoch_history": [{"epoch": 2}]}
    assert not fake_enabled.loaded

    saved_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "cuda_rng" in saved_payload

    # Backward compatibility when loading older resume checkpoints without cuda_rng
    del saved_payload["cuda_rng"]
    legacy_path = tmp_path / "legacy_resume.pt"
    torch.save(saved_payload, legacy_path)
    s2, u2, t2, e2 = load_epoch_resume(legacy_path, model2, opt2, disabled_scaler)
    assert (s2, u2, t2, e2) == (3, 150, 1234, {"epoch_history": [{"epoch": 2}]})
