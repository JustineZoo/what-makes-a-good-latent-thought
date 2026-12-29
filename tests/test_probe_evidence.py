"""Guard metadata and paired reconstruction claims without opening a GPU or scheduler."""
from pathlib import Path
import pickle

import pytest

from scripts import check_probe_evidence as probes, check_replay_metadata as headers, results_book as book


def test_metadata_reader_handles_repeated_strings_and_rejects_nested_fields():
    payload = {"system": "colar", "state_dict": {"layer.lora_A.weight": 1},
               "cfg": {"system": "colar", "epochs": 10, "flag": False, "rate": 0.0001}}
    names, cfg = headers.pt_metadata(pickle.dumps(payload, protocol=2))
    assert names == ["layer.lora_A.weight"] and cfg == payload["cfg"]
    payload["cfg"]["extra"] = ["nested"]
    with pytest.raises(ValueError):
        headers.pt_metadata(pickle.dumps(payload, protocol=2))


def test_every_lora_layer_side_and_target():
    names = []
    for layer in range(16):
        for target in headers.TARGETS:
            block = "mlp" if target in {"up_proj", "gate_proj", "down_proj"} else "self_attn"
            for side in "AB":
                names.append(f"base_model.model.model.layers.{layer}.{block}.{target}.lora_{side}.weight")
    headers.check_keys(names)
    for bad in (names[:-1], names + names[:1], names[:-1] + [names[0]],
                [n.replace("self_attn", "mlp") for n in names]):
        with pytest.raises(ValueError):
            headers.check_keys(bad)


def test_projection_width_pairing_and_direction():
    row = dict(index=0, length=2, width=4, solo=.5, trimmed=1., batch=1.,
               solo_hash="0"*64, batch_hash="1"*64, prefix_changes=1)
    same = dict(row, index=1, length=4, solo=1., prefix_changes=0, solo_hash="1"*64)
    result = probes.compare_rows([row, same])
    assert result["improved"] == result["padded"] == result["changed_prefix"] == 1
    assert result["trim_changes"] == result["worsened"] == result["same_width_changes"] == 0
    for bad in (dict(index=1), dict(width=3), dict(prefix_changes=0), dict(batch=float("nan")),
                dict(solo_hash="invalid")):
        with pytest.raises(ValueError):
            probes.compare_rows([dict(row, **bad), same])


def test_eos_summary_rejects_inconsistent_accounting():
    rates = dict(n_gold_steps=2, n_pred_steps=1, n_problems=1, step_value_decodability=.5,
                 full_step_decodability=.5, problem_value_decodability=0., problem_full_step_decodability=0.,
                 valid_step_rate=1.)
    obj = dict(eos_stop=True, fixed_out_len=192,
               error_decomposition=dict(reconstruction_drop=.5, generation_drop=0., total_step_drop=.5))
    for stage in ("reconstruction_ceiling", "teacher_forced", "free_running"):
        obj[stage] = dict(n=1, answer_accuracy=1., step_exact_accuracy=.5, error_type_counts={"none": 1})
    for name in ("reconstruction_decodability", "teacher_forced_decodability", "free_running_decodability",
                 "recon_gold_len_diag", "tf_gold_len_diag"):
        obj[name] = rates
    keys = ["recon", "tf", "fr"]
    tail = obj["tail_diagnostics"] = dict(n_examples=1, n_hit_eos=dict.fromkeys(keys, 1),
                                        trailing_junk_count=dict.fromkeys(keys, 0), n_pred_over_n_gold=dict.fromkeys(keys, .5))
    assert "StepFullDecod=50.00%" in probes.score_line("example", obj, 1, 2)
    for field in ("n_hit_eos", "trailing_junk_count", "n_pred_over_n_gold"):
        bad = dict(tail, **{field: dict.fromkeys(keys, 2)})
        with pytest.raises(ValueError):
            probes.score_line("example", dict(obj, tail_diagnostics=bad), 1, 2)
    with pytest.raises(ValueError):
        probes.score_line("example", dict(obj, error_decomposition={}), 1, 2)


def test_header_and_probe_limits_cannot_be_promoted(monkeypatch):
    text = Path("results_log.md").read_text()
    for note in ("METADATA ONLY", "TF and FR unresolved", "only remaining difference"):
        assert note in text
        with pytest.raises(ValueError):
            book.check_document(text.replace(note, "VERIFIED — CURRENT"))
    monkeypatch.setattr(headers, "source", lambda: "0"*64)
    with pytest.raises(ValueError, match="stale checkpoint"):
        book.metadata_ledger()
    monkeypatch.setattr(probes, "source", lambda: "0"*64)
    with pytest.raises(ValueError, match="stale probe"):
        book.probe_ledger()
