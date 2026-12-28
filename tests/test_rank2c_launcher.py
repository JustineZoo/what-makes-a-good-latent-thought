"""Unit tests for scripts/rank2c_upstream_codi_launcher.py."""
from __future__ import annotations

from pathlib import Path

from scripts.rank2c_upstream_codi_launcher import (
    make_path_redirect_open,
    map_from_pretrained_kwargs,
    map_trainer_kwargs,
)


def test_path_redirect_open(tmp_path: Path) -> None:
    target = tmp_path / "alt.json"
    target.write_text('{"ok": true}')
    wrapped = make_path_redirect_open(open, "/home/ubuntu/coconut/data/prontoqa_train.json", str(target))
    with wrapped("/home/ubuntu/coconut/data/prontoqa_train.json") as fh:
        assert fh.read() == '{"ok": true}'


def test_kwarg_shims() -> None:
    tr = map_trainer_kwargs({"model": 1, "tokenizer": "tok"}, has_tokenizer_param=False)
    assert "tokenizer" not in tr and tr["processing_class"] == "tok"
    tr2 = map_trainer_kwargs({"model": 1, "tokenizer": "tok"}, has_tokenizer_param=True)
    assert tr2["tokenizer"] == "tok"

    fp = map_from_pretrained_kwargs({"torch_dtype": "fp16", "resume_download": True}, has_torch_dtype=False)
    assert "torch_dtype" not in fp and "resume_download" not in fp and fp["dtype"] == "fp16"
