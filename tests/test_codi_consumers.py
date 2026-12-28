from pathlib import Path

from scripts.bench_m3_logic_bs1_matched import _logic_model_specs


def test_faithful_paths_only():
    for task in ("prontoqa", "prosqa"):
        [(label, _, template)] = [spec for spec in _logic_model_specs(task) if spec[1] == "codi"]
        assert template == f"outputs/m3_{task}_codi_faithful_k6_15ep_s{{}}"
        assert "faithful" in label
    for name in ("bench_m3_bs1_matched", "causal_latent_eval", "codi_redundancy_audit", "eval_gsm8k_rq3_3seed"):
        source = Path(f"scripts/{name}.py").read_text()
        assert "m3_gsm8k_codi_faithful_k6" in source
        assert "m3_codi_k6" not in source and "m3_prosqa_codi_k6" not in source
        assert "faithful_codi_kwargs" in source
