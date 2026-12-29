"""Verify pinned historical calculations without querying a scheduler or approving executions."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from scripts import current_runs as run, frozen_eval, result_evidence as ev, review_metrics as metrics
from scripts.current_runs import require

SIZES = {"gsm8k": (500, 1319), "gsm8k_nl": (500, 1319), "prontoqa": (200, 800), "prosqa": (300, 500)}
MODEL = "colar/models/llms/Llama-3.2-1B-Instruct/config.json"


def count(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0 and
            abs(value-round(value)) < 1e-7, f"invalid inferred count {value}")
    return round(value)


def check_rates(d, n, gold):
    require(d.get("n_problems", n) == n and d["n_gold_steps"] == gold and
            type(d["n_pred_steps"]) is int and d["n_pred_steps"] >= 0, "incorrect trace denominator")
    for key, size in (("full_step_decodability", gold), ("step_value_decodability", gold),
                      ("valid_step_rate", d["n_pred_steps"]), ("problem_full_step_decodability", n),
                      ("problem_value_decodability", n)):
        if key.startswith("problem_") and "n_problems" not in d:
            continue
        x = ev.rate(d[key])
        require(size or x == 0, "rate with zero denominator")
        count(x*size)


def check_score(record, n, counts):
    ev.answer(record, n)
    errors = record["error_type_counts"]
    require(all(type(v) is int and v >= 0 for v in errors.values()) and sum(errors.values()) == n,
            "bad error total")
    ev.rate(record["step_exact_accuracy"])
    counts["score summaries"] += 1
    if "mean_n_latent_forward" in record:
        count(record["mean_n_latent_forward"]*n)
        counts["latent means"] += 1


def check_samples(record, split, counts, *, codi=False):
    from dlm.eval.gsm8k_metrics import score_prediction
    from scripts.regrade_records import field, grade
    if codi:
        from dlm.train.train_codi import extract_codi_pred_answer as field
    samples = record["sample_predictions"]
    require(len(samples) == 5, "missing saved examples")
    for row in samples:
        value = field(row["raw_pred"])
        require(value == row["extracted"], "answer extraction differs")
        if split == "gsm_hard":
            hit = grade(row, True, True)[1]
        else:
            hit = score_prediction("#### " + value, [], row["gold"], answer_only=True).answer_correct
        require(hit is row["correct"], "sample correctness differs")
        counts["CODI samples" if codi else "non-CODI samples"] += 1


def timing_panel(data, cfg, counts):
    require(data["meta"]["dtype"] == "torch.bfloat16" and "A100" in data["meta"]["gpu_name"]
            and data["meta"]["n_samples"] == 200, "wrong recorded panel settings")
    for model, values in data["per_seed"].items():
        if "codi" in model or model.endswith("_with_verify"):
            continue
        require(set(values) == set(ev.SEEDS), "missing timing seed")
        for row in values.values():
            metrics.timing_values(row, cfg)
            counts["panel timing records"] += 1
        for field in ("ms_per_sample", "mean_kv_tokens", "mean_kv_kb", "wall_clock_sec"):
            xs = [x[field] for x in values.values()]
            summary = data["summary"][model][field]
            require(math.isclose(statistics.mean(xs), summary["mean"], rel_tol=1e-12) and
                    math.isclose(statistics.stdev(xs), summary["std"], rel_tol=1e-12, abs_tol=1e-12),
                    f"wrong sample statistics {model} {field}")
        counts["timing cohorts"] += 1


def check_file(path, obj, cfg, gold, counts):
    name = path.name
    ds = next((k for k in ("prontoqa", "prosqa") if k in path.parent.name), "gsm8k")
    dev, test = SIZES[ds]
    if name == "codec_metrics.json":
        ds = obj.get("dataset", ds)
        require(ds in SIZES and SIZES[ds] == (dev, test), "wrong codec split")
        ev.codec_values(obj, dev, test)
        counts["gate pass" if obj["gate_passed"] else "gate fail"] += 1
        for i, key in enumerate(("dev_ceiling", "test_ceiling")):
            row = obj[key]
            check_score(row, (dev, test)[i], counts)
            if "decodability" in row:
                check_rates(row["decodability"], row["n"], gold[ds][i])
                counts["codec decodability"] += 1
    elif name == "metrics.json":
        require(obj["dataset"] == ds and obj["seed"] == int(path.parent.name[-1]), "bad baseline")
        for key, n in (("validation", dev), ("test", test)):
            check_score(obj[key], n, counts)
    elif name == f"metrics_{ds}.json":
        check_score(obj, test, counts)
        check_samples(obj, ds, counts, codi="_codi_" in path.parent.name)
        if "codec_decoded_trace" in obj:
            for key in ("teacher_forced_trace", "codec_decoded_trace"):
                check_score(obj[key], test, counts)
            check_rates(obj["decodability"], test, gold[ds][1])
            counts["generator traces"] += 1
    elif name == "metrics_ood.json":
        require({"svamp", "gsm_hard", "multiarith"} <= obj.keys(), "missing OOD")
        for key, row in obj.items():
            check_score(row, {"svamp": 300, "gsm_hard": 1319, "multiarith": 180, "prosqa": 500}[key], counts)
            check_samples(row, key, counts)
            counts["OOD summaries"] += 1
    elif name.startswith("probe_decomposition_eos_"):
        require(obj["eos_stop"] is True and obj["fixed_out_len"] == 192, "wrong EOS metadata")
        for stage, key in (("reconstruction_ceiling", "reconstruction_decodability"),
                           ("teacher_forced", "teacher_forced_decodability"),
                           ("free_running", "free_running_decodability")):
            check_score(obj[stage], test, counts)
            check_rates(obj[key], test, gold[ds][1])
        counts["EOS probes"] += 1
    elif name in ("efficiency_bs1.json", "efficiency_gsm8k.json"):
        metrics.timing_values(obj, cfg)
        counts["standalone timing records"] += 1
    elif name in ("m3_gsm8k_bs1_a100_matched.json", "m3_prosqa_bs1_a100_matched.json"):
        timing_panel(obj, cfg, counts)


def datasets(root, cache):
    import pyarrow as pa
    from dlm.data import prontoqa_nl as pq, prosqa as ps, gsm8k_aug as gsm
    from dlm.eval.gsm8k_metrics import compute_step_decodability
    result = {}
    for ds, loader, audit in (("prontoqa", pq.load_prontoqa_nl_split, pq.audit_prontoqa_nl_shortcuts),
                              ("prosqa", ps.load_prosqa_split, ps.audit_prosqa_shortcuts)):
        paths = {s: root / f"data/{ds}/{ds}_{s}.json" for s in ("train", "valid", "test")}
        data = {s: loader(s, local_path=str(p)) for s, p in paths.items()}
        pq.assert_disjoint_splits(data)
        report = audit(data["test"])
        report["split_disjointness"] = pq.check_split_disjointness(data)
        if ds == "prosqa":
            report["per_split_shortcuts"] = {s: audit(rows) for s, rows in data.items()}
        require(report == run.read(root / f"outputs/{ds}_shortcut_audit.json"), f"shortcut discrepancy {ds}")
        result[ds] = dict(steps=[sum(compute_step_decodability("", x.steps)["n_gold_steps"] for x in data[s])
                                 for s in ("valid", "test")], files={s: run.sha_file(p) for s, p in paths.items()},
                          counts=report["split_disjointness"]["counts"], best=report["max_prompt_heuristic_acc"],
                          shortcut_free=report["shortcut_free"])
    for ds in ("gsm8k", "gsm8k_nl"):
        name = "gsm8k-aug" if ds == "gsm8k" else "gsm8k-aug-nl"
        revision = gsm._DEFAULT_HF_REVISIONS["whynlp/" + name]
        folder = cache / f"whynlp___{name}/default/0.0.0" / revision
        result[ds] = dict(steps=[], files={})
        for s in ("validation", "test"):
            path = folder / f"{name}-{s}.arrow"
            rows = pa.ipc.open_stream(str(path)).read_all().to_pylist()
            frozen_eval.check_order(s, ((x["question"], str(x["answer"])) for x in rows))
            result[ds]["files"][s] = run.sha_file(path)
            result[ds]["steps"].append(sum(compute_step_decodability("", x["steps"])["n_gold_steps"] for x in rows))
    return result


def audit(root, cache, model):
    pins = dict(line.split("  ")[::-1] for line in frozen_eval.MANIFEST.read_text().splitlines())
    require(run.sha_file(model) == pins[MODEL], "wrong model config")
    cfg = run.read(model)
    manifest = Path("configs/metric_sources.sha256")
    counts = Counter()
    files = {}
    for line in manifest.read_text().splitlines():
        digest, path = line.split("  ")
        require(path not in files and path.startswith("outputs/") and ".." not in Path(path).parts, "invalid input")
        require(run.sha_file(root / path) == digest, f"changed input {path}")
        files[path] = digest
    data = datasets(root, cache)
    gold = {ds: info["steps"] for ds, info in data.items()}
    for rel in files:
        p = root / rel
        if p.suffix == ".json":
            try:
                check_file(p, run.read(p), cfg, gold, counts)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{rel} {exc}") from exc
    return dict(manifest=run.sha_file(manifest), files=len(files), datasets=data, counts=dict(counts))


RECORD = Path("configs/offline_review.json")


def source():
    return metrics.source_pin(["scripts/check_offline_results.py", "scripts/check_probe_padding.py",
                               "scripts/review_metrics.py", "scripts/historical_review.py",
                               "configs/metric_sources.sha256", "configs/frozen_inputs.sha256",
                               "scripts/run_unified_colar_probe.py", "scripts/frozen_eval.py",
                               "scripts/result_evidence.py", "scripts/regrade_records.py", "scripts/current_runs.py",
                               *sorted(Path("dlm").rglob("*.py"))])


def probe_check(root, cache):
    from scripts.check_probe_padding import audit as test_padding, summarize
    from dlm.data.gsm8k_aug import _DEFAULT_HF_REVISIONS
    revision = _DEFAULT_HF_REVISIONS["whynlp/gsm8k-aug"]
    arrow = cache / "whynlp___gsm8k-aug/default/0.0.0" / revision / "gsm8k-aug-test.arrow"
    checks = {}
    for c in frozen_eval.FACTORS:
        trial = test_padding(root, arrow, c)
        info = {k: trial[k] for k in ("torch", "tokenizer", "test_steps", "longest", "traces")}
        require(checks.setdefault("inputs", info) == info, "inconsistent probe input")
        checks[str(c)] = summarize(trial)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Root containing data/ and outputs/")
    parser.add_argument("--cache", type=Path, required=True, help="Offline Hugging Face datasets directory")
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--probe-root", type=Path, help="Also repeat the small CPU padding diagnostic")
    parser.add_argument("--compare", action="store_true", help="Check against the recorded offline review")
    args = parser.parse_args()
    report = dict(source=source(), evidence=audit(args.root, args.cache, args.model_config))
    if args.probe_root:
        report["padding"] = probe_check(args.probe_root, args.cache)
    if args.compare:
        expected = run.read(RECORD)
        require(all(expected[k] == v for k, v in report.items()), "changed offline review")
    print(json.dumps(report, indent=2, allow_nan=False))
