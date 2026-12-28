"""Unit tests for scripts/rank2b_eval_dilgren_prontoqa_codi.py."""
from __future__ import annotations

from scripts.rank2b_eval_dilgren_prontoqa_codi import remap_zhenyi_codi_state_dict


def test_remap_zhenyi_codi_state_dict() -> None:
    sd = {
        "codi.base_model.model.model.embed_tokens.weight": "emb",
        "prj.1.weight": "w1",
        "prj.1.bias": "b1",
        "prj.3.weight": "w3",
        "prj.3.bias": "b3",
        "prj.ln.weight": "lnw",
        "prj.ln.bias": "lnb",
    }
    l_sd, p_sd = remap_zhenyi_codi_state_dict(sd)
    assert list(l_sd.keys()) == ["base_model.model.model.embed_tokens.weight"]
    assert sorted(p_sd.keys()) == ["0.bias", "0.weight", "2.bias", "2.weight", "3.bias", "3.weight"]
