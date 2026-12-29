"""Produce review candidates from scoped, immutable inputs. Never write approvals."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from scripts import current_runs as run, frozen_eval as frozen, replay_panel as panel
from scripts import check_synthetic as bbh, result_evidence as ev, regrade_records as grade
from scripts.current_runs import require

REVIEWS = Path("configs/reviewed_metrics.json")
ANSWERS = Path("configs/reviewed_answers.json")
AUDIT = Path("outputs/verification_20261228_1919/track_a")
AUDIT_JOB = "1164501"
LOGIC_ORDER = "3df89615aa10f0391bc036e28dc4c7e04874d6628e3356278669cf86c780f71a"
CURRENT = "[VERIFIED — CURRENT]"
LINK = "[Reviewed replacement](#claim-ledger)"
DUE = "[REVIEW DUE]"
SIZES = dict(panel.SIZES, validation=500)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_pin(paths):
    return digest({str(p): run.sha_file(Path(p)) for p in paths})


def cpu_pin(key):
    if key == "data":
        return source_pin(["scripts/audit_track_a_data.py", "dlm/data/gsm8k_aug.py", "configs/metric_sources.sha256"])
    if key == "bbh":
        return source_pin([bbh.REPORT, bbh.PINS, "scripts/recheck_synthetic.py", "scripts/check_synthetic.py",
                           *sorted(Path("dlm").rglob("*.py"))])
    require(key == "recounts", "unknown CPU review")
    return source_pin([grade.RECORDS, "configs/metric_sources.sha256", "scripts/regrade_records.py",
                       "scripts/check_diagnostics.py", "scripts/result_evidence.py", "dlm/eval/gsm8k_metrics.py"])


def data_record():
    """Compare the actual data split and nonblank steps against the saved CPU run."""
    from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
    from dlm.data.prontoqa_nl import assert_disjoint_splits
    path = AUDIT / "outputs/track_a_data_audit.json"
    counts = run.read(path)["step_count_audit"]
    log = (AUDIT / "audit.out").read_text()
    err = (AUDIT / "audit.err").read_text()
    from dlm.data.gsm8k_aug import _DEFAULT_HF_REVISIONS
    require(f"job {AUDIT_JOB} has been allocated" in err and "Traceback" not in err and
            _DEFAULT_HF_REVISIONS["whynlp/gsm8k-aug"] in err, "bad audit launch or cache revision")
    splits = load_gsm8k_aug_splits(mode="cot", seed=0)
    assert_disjoint_splits(splits)
    results = {}
    for label, rows in (("train_full", splits["train"]), ("train_5000", splits["train"][:5000]),
                        ("validation", splits["validation"]), ("test", splits["test"])):
        if label in ("validation", "test"):
            frozen.check_order(label, ((r.question, r.answer) for r in rows))
        n = len(rows)
        steps = sum(bool(s.strip()) for r in rows for s in r.steps)
        raw = counts[label]
        require((raw["n_examples"], raw["total_steps"], raw["mean_steps_per_trace"]) == (n, steps, steps/n)
                and re.search(rf"(?m)^\s*{label}\s+\| n=\s*{n} \| total_steps=\s*{steps} ", log),
                f"step recount mismatch {label}")
        results[label] = [n, steps]
    return dict(source=cpu_pin("data"), job=AUDIT_JOB, counts=results,
                files=source_pin([path, AUDIT / "audit.out", AUDIT / "audit.err"]))


@dataclass(frozen=True)
class Scope:
    kind: str
    split: str
    family: str
    tasks: tuple[str, ...]

    @property
    def key(self):
        return f"{self.kind}/{self.split}/{self.family}"

    @property
    def n(self):
        return 200 if self.kind == "timing" else SIZES[self.split]

    def source(self, seed):
        task = self.tasks[seed]
        module = frozen if task in frozen.TASKS else panel if task in panel.TASKS else run
        return module, module.directory(task)


def catalog():
    """One legal producer per measure, split, family and seed. No cross-protocol pooling."""
    for base in ("gsm8k", "prontoqa"):
        tasks = tuple(f"{base}-{s}" for s in range(3))
        for family in panel.families(tasks[0]):
            yield Scope("timing", base, family, (f"timing-{base}",)*3)
            for split in ((base,) if base == "prontoqa" else frozen.SPLITS[1:]):
                sources = tuple(t if split in panel.splits(t, family) else "replay" for t in tasks)
                yield Scope("answer", split, family, sources)
                if family not in ("cot", "nocot") and split == base:
                    yield Scope("length", split, family, sources)
            if family in ("rb_gen", "rap_gen"):
                yield Scope("trace", base, family, tasks)
            # Route B seed zero has no TF or ceiling in the paired replay.
    for family in (*ev.C1, *ev.M1, *ev.M2):
        tasks = tuple(t for t in frozen.TASKS if family in frozen.groups(t))
        for split in frozen.SPLITS:
            yield Scope("frozen", split, family, tasks)
        yield Scope("length", "gsm8k", family, tasks)
        if len(frozen.paths(tasks[0], family)) > 1:
            yield Scope("trace", "gsm8k", family, tasks)
            yield Scope("gate", "validation", family, tasks)
            yield Scope("ceiling", "gsm8k", family, tasks)
    for kind in ("codi", "timing", "length", "probe"):
        stage = "probe" if kind == "probe" else "epoch10"
        yield Scope(kind, "gsm8k", "codi_v2", tuple(f"{stage}-{s}" for s in range(3)))


def checked_counts(raw, split, n, *, codi=False):
    """Regrade from the raw generation, including independent split-order verification."""
    from dlm.eval.gsm8k_metrics import score_prediction, extract_final_answer_text, parse_decimal
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    require(len(rows) == n, "wrong test denominator")
    pairs = ((r["question"], r["gold"]) for r in rows)
    if split == "prontoqa":
        require(grade.pair_digest(pairs) == LOGIC_ORDER, "wrong logic split or order")
    else:
        frozen.check_order(split, pairs)
    correct = parsed = 0
    for i, r in enumerate(rows):
        require(type(r["idx"]) is int and r["idx"] == i and r["question"], "invalid example")
        if "pred_text" in r:
            text = r["pred_text"]
        else:
            field = grade.field(r["raw_pred"])
            if codi:
                from dlm.train.train_codi import extract_codi_pred_answer
                field = extract_codi_pred_answer(r["raw_pred"])
            require(field == r["extracted"], "wrong answer extraction")
            text = "#### " + field
        if split == "gsm_hard":
            ok, hit = grade.grade(r, "pred_text" not in r, True)
        else:
            hit = score_prediction(text, [], r["gold"], answer_only=True).answer_correct
            ok = (bool(re.search(r"(?i)\b(?:true|false)\.?\s*$", text)) if split == "prontoqa"
                  else parse_decimal(extract_final_answer_text(text)) is not None)
        require(hit is r["answer_correct"] and (not hit or ok), f"regrade mismatch at {i}")
        correct += int(hit)
        parsed += int(ok)
    return correct, parsed, rows


@lru_cache(maxsize=2)
def trace_targets(split):
    if split == "prontoqa":
        from dlm.data.prontoqa_nl import load_prontoqa_nl_split
        rows = load_prontoqa_nl_split("test", local_path="data/prontoqa/prontoqa_test.json")
        require(grade.pair_digest((r.question, r.answer) for r in rows) == LOGIC_ORDER, "changed logic targets")
        return rows
    from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
    require(split == "gsm8k", "missing trace targets")
    rows = load_gsm8k_aug_splits(mode="cot", seed=0)["test"]
    frozen.check_order(split, ((r.question, r.answer) for r in rows))
    return rows


def check_decoded(rows, targets, metrics):
    """Recompute free-running recovery, errors and decodability from the saved generation."""
    from dlm.eval.gsm8k_metrics import (compute_step_decodability, score_prediction,
                                       summarize_decodability, summarize_results)
    require(len(rows) == len(targets) > 0, "partial decoded trace")
    scored, dec = [], []
    for i, (row, target) in enumerate(zip(rows, targets)):
        require((row["idx"], row["question"], row["gold"]) == (i, target.question, target.answer),
                "wrong trace target")
        decoded = row["decoded_trace"]
        scored.append(score_prediction(decoded, target.steps, target.answer))
        dec.append(compute_step_decodability(decoded, target.steps))
    require(summarize_results(scored) == metrics["codec_decoded_trace"] and
            summarize_decodability(dec) == metrics["decodability"], "decoded trace disagreement")


def trace_values(metrics, n, *, probe=False):
    dec = metrics["free_running_decodability" if probe else "decodability"]
    fr = metrics["free_running" if probe else "codec_decoded_trace"]
    require(dec["n_problems"] == fr["n"] == n, "partial trace")
    gold, pred = dec["n_gold_steps"], dec["n_pred_steps"]
    require(type(gold) is type(pred) is int and gold > 0 and pred >= 0, "invalid step counts")
    values = dict(gold=gold, predicted=pred, FR=ev.rate(fr["step_exact_accuracy"]))
    for label, key, denominator in (("StepFull", "full_step_decodability", gold),
                                    ("ProbAll", "problem_full_step_decodability", n),
                                    ("Valid", "valid_step_rate", pred)):
        rate = ev.rate(dec[key])
        require(abs(rate*denominator - round(rate*denominator)) < 1e-7 and (denominator or not rate),
                f"invalid {label} denominator")
        values[label] = rate
    if probe:
        require(metrics["eos_stop"] is True and metrics["fixed_out_len"] == 192
                and metrics["n_examples"] == n, "wrong EOS probe")
    else:
        tf, ceiling = metrics["teacher_forced_trace"], metrics["ceiling"]
        require(tf["n"] == ceiling["n"] == n, "short decomposition")
        values.update(TF=ev.rate(tf["step_exact_accuracy"]), ceiling=ev.rate(ceiling["step_exact_accuracy"]))
    return values


def timing_values(rec, cfg):
    """Recompute milliseconds and theoretical BF16 K+V footprint from unrounded fields."""
    n = rec["n_samples"]
    require(n == 200 and all(type(rec[k]) in (float, int) and 0 < rec[k] < math.inf
                              for k in ("wall_clock_sec", "ms_per_sample", "mean_kv_tokens", "mean_kv_kb")),
            "invalid timing record")
    tokens = rec["mean_kv_tokens"]
    require(abs(tokens*n - round(tokens*n)) < 1e-6, "fractional token total")
    kib = 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"] * 2 * tokens / 1024
    require(math.isclose(kib, rec["mean_kv_kb"], rel_tol=1e-12) and
            math.isclose(rec["wall_clock_sec"] * 1000/n, rec["ms_per_sample"], rel_tol=1e-12),
            "latency or KV mismatch")
    return dict(ms=rec["ms_per_sample"], KV_KiB=kib)


def measure(scope, seed, *, directory=None):
    task, family, split = scope.tasks[seed], scope.family, scope.split
    module, d = scope.source(seed)
    if directory is not None:
        d = directory
    n = scope.n
    if scope.kind == "timing":
        rec = (run.read(d / "efficiency_bs1.json") if module is run else
               run.read(d / "timing_panel.json")["per_seed"][family][f"s{seed}"])
        cfg = Path(run.MODEL) / "config.json"
        require(run.sha_file(cfg) == frozen.inputs("m1-0")[str(cfg)], "changed timing model")
        return timing_values(rec, run.read(cfg))
    if scope.kind == "probe":
        return trace_values(run.read(d / "probe_decomposition_eos_fixed.json"), n, probe=True)
    if scope.kind in ("gate", "ceiling"):
        gate = run.read(d / f"{family}_{split}_ceiling.json")
        require(split != "validation" or ev.rate(gate["step_exact_accuracy"]) >= .95, "failed reconstruction")
        return dict(ceiling=gate["step_exact_accuracy"], answer=ev.answer(gate, n))
    name = f"{family}_bs1" if task == "replay" else f"{family}_{split}"
    codi = family == "codi_v2"
    metrics = run.read(d / ("metrics_gsm8k.json" if codi else name + ".json"))
    raw = d / ("preds_test.jsonl" if codi else name + ".jsonl")
    if scope.kind == "trace":
        check_decoded([json.loads(line) for line in raw.read_text().splitlines()], trace_targets(split), metrics)
        if module is frozen:
            metrics["ceiling"] = run.read(d / f"{name}_ceiling.json")
        return trace_values(metrics, n)
    total, parsed, rows = checked_counts(raw, split, n, codi=codi)
    require(ev.answer(metrics, n) == total/n, "incorrect summary")
    if scope.kind == "length":
        counts = [r["n_latent_forward"] for r in rows]
        require(all(type(x) is int and x >= 0 for x in counts) and
                sum(counts)/n == metrics["mean_n_latent_forward"], "incorrect latent counts")
        return dict(latents=sum(counts)/n)
    return dict(correct=total, parsed=parsed)


def candidate(scope, jobs):
    result = []
    for seed, task in enumerate(scope.tasks):
        state, jid = jobs[task]
        require(state == "COMPLETED", f"unfinished {task}")
        module, d = scope.source(seed)
        receipt = d / f"{task}.json"
        info = run.read(receipt)
        require((info["task"], info["job"], info["implementation"]) == (task, jid, module.fingerprint()),
                "wrong producer")
        result.append(dict(job=jid, implementation=info["implementation"], receipt_sha256=run.sha_file(receipt),
                           **measure(scope, seed)))
    check_record(scope, jobs, result, disk=False)
    return result


def check_record(scope, jobs, records, disk):
    fields = {"timing": {"ms", "KV_KiB"}, "length": {"latents"}, "gate": {"ceiling", "answer"},
              "trace": {"gold", "predicted", "FR", "StepFull", "ProbAll", "Valid", "TF", "ceiling"},
              "probe": {"gold", "predicted", "FR", "StepFull", "ProbAll", "Valid"}}
    fields["ceiling"] = fields["gate"]
    keys = fields.get(scope.kind, {"correct", "parsed"})
    require(len(records) == len(scope.tasks) in (1, 3), "wrong seed count")
    require(len({jobs[t][1] for t in scope.tasks}) == len(set(scope.tasks)), "duplicated producer")
    if len(set(scope.tasks)) == 1:
        require(len({r["receipt_sha256"] for r in records}) == 1, "mixed receipts for one producer")
    for i, entry in enumerate(records):
        require(set(entry) == keys | {"job", "implementation", "receipt_sha256"}, "invalid fields")
        require(jobs[scope.tasks[i]] == ("COMPLETED", entry["job"]) and
                re.fullmatch("[0-9a-f]{64}", entry["receipt_sha256"]) and
                scope.source(i)[0].fingerprint() == entry["implementation"], "unreviewed or stale launch")
        for k in keys:
            x = entry[k]
            require(type(x) in (float, int) and math.isfinite(x) and x >= 0, "invalid score")
            if k in ("correct", "parsed", "gold", "predicted"):
                require(type(x) is int, "non-integer count")
            elif k in ("ms", "KV_KiB"):
                require(x > 0, "invalid timing")
            elif k != "latents":
                require(x <= 1, "invalid rate")
        if "correct" in keys:
            require(entry["correct"] <= entry["parsed"] <= scope.n, "invalid counts")
        if scope.kind == "gate":
            require(entry["ceiling"] >= .95, "failed gate")
    if disk:
        require(records == candidate(scope, jobs), f"review differs from disk {scope.key}")


def approvals(jobs, *, disk=False):
    data = run.read(REVIEWS)
    require(set(data) == {"cpu", "metrics"} and set(data["cpu"]) <= {"data", "bbh", "recounts"},
            "unknown review type")
    cpu = data["cpu"]
    for key, record in cpu.items():
        require(record["source"] == cpu_pin(key), f"stale {key} review")
        if key == "data":
            require(record["job"] == AUDIT_JOB and set(record["counts"]) ==
                    {"train_full", "train_5000", "validation", "test"}, "incomplete audit")
            require(re.fullmatch("[0-9a-f]{64}", record["files"]) and
                    all(type(n) is int and n > 0 and type(total) is int and total >= 0
                        for n, total in record["counts"].values()), "invalid recount")
            if disk:
                require(record == data_record(), "changed data or audit evidence")
        elif key == "bbh":
            reference = run.read(bbh.REPORT)["files"]
            require(record.get("repeat") == digest({Path(k).name: h for k, h in reference.items()}),
                    "missing or changed BBH repeat")
        else:
            require(set(record) == {"source"}, "unknown evidence")
    scopes = {s.key: s for s in catalog() if s.kind != "answer"}
    for key, records in data["metrics"].items():
        require(key in scopes, "unknown measurement")
        check_record(scopes[key], jobs, records, disk)
    return data


def ledger(data):
    lines = []
    cpu = data["cpu"]
    if "data" in cpu:
        lines += [f"**{CURRENT} GSM8K-Aug nonempty step counts.** CPU recount, job {AUDIT_JOB} "
                  f"([evidence](configs/reviewed_metrics.json), `{AUDIT}/outputs/track_a_data_audit.json`). "
                  "The verifier counts nonblank steps over all rows in the offline split, retaining duplicates "
                  "and zero-step rows. The training prefix overlaps the training split. This covers counts only. "
                  "Counts do not establish token identity or trained LoRA targets.", ""]
        for split, (n, steps) in cpu["data"]["counts"].items():
            lines.append(f"- `{split}` gives {steps:,} steps over {n:,} examples ({steps/n:.2f} per example).")
        lines.append("")
    if "bbh" in cpu:
        lines += [f"**{CURRENT} [Frozen BBH replay](#frozen-bbh-replay) only.** "
                  "The CPU replay reproduced the saved masks and prediction hashes. Accuracy requires the full "
                  "five-object state after the last swap. Intermediate states are excluded. "
                  "The three positions identify distinct checkpoint files. Their training seed and update count "
                  "are absent from the weights. Do not infer training provenance, historical GPU parity or transfer.", ""]
    if "recounts" in cpu:
        lines += ["**Historical calculations checked separately.** The CPU review covers the "
                  "[saved prediction checks](#saved-prediction-checks), Table 8c paired decisions, Table 8d "
                  "correctness transitions, Table 8e regraded intervention decisions and Table 8f edit-label "
                  "counts only. Original implementations and causal interpretations remain unverified.", ""]
    if data["metrics"]:
        lines += ["**Reviewed replays by metric.** Values follow seed order. Single files are pilots only. "
                  "Three-seed means use sample SD (ddof=1). Full-split answer rates include parse failures. "
                  "A100 BF16 bs=1 except CODI v2 test bs=32 and its EOS probe on A100 MIG bs=16. "
                  "Timing covers the synchronized prefix only. KV is theoretical KiB. Trace rates use problem means for ceiling, TF, "
                  "FR and ProbAll, gold steps for StepFull and predicted steps for Valid. "
                  "Summary-only measurements do not establish per-example parity or training provenance.", ""]
    for scope in catalog():
        key = scope.key
        if key not in data["metrics"]:
            continue
        rows = data["metrics"][key]
        label = CURRENT if len(rows) == 3 else "[REVIEWED PILOT — s0]"
        sources = ", ".join(f"{r['job']} `{scope.source(i)[1]}/{scope.tasks[i]}.json`" for i, r in enumerate(rows))
        fields = sorted(set(rows[0]) - {"job", "receipt_sha256", "implementation"})
        values = []
        for field in fields:
            xs = [r[field] for r in rows]
            values.append(f"{field} " + " / ".join(f"{v:.6g}" for v in xs))
            if field not in ("parsed", "gold", "predicted") and len(xs) == 3:
                rates = [x/scope.n for x in xs] if field == "correct" else xs
                values.append(f"mean {statistics.mean(rates):.6g} ± {statistics.stdev(rates):.6g} (ddof=1, training-seed SD)")
        lines.append(f"- {label} `{key}` n={scope.n} per seed, " + ", ".join(values) + ". " + sources)
    return lines


def inventory(jobs):
    """Show exact outstanding measures and producers separately from historical evidence."""
    seen = set(run.read(REVIEWS)["metrics"]) | {"answer/" + k for k in run.read(ANSWERS)}
    from scripts import historical_review as historical
    seen.update("answer/" + k for k in historical.prior_answers(jobs, run.read(ANSWERS)))
    for scope in catalog():
        if scope.key in seen:
            state = "reviewed"
        elif any(jobs[t][0] != "COMPLETED" for t in scope.tasks):
            state = "waiting"
        else:
            state = "due"
        yield scope, state


def require_scope(jobs, key):
    """Require a full review of this exact scope, never grant approval by proximity."""
    if key.startswith("saved/"):
        from scripts import historical_review as historical
        groups = historical.saved(approvals(jobs)["cpu"], grade.reviewed())
        require(key in groups and len(groups[key][1]) == 3, "unsupported saved calculation or pilot")
        return
    if key in ("cpu/data", "cpu/bbh"):
        require(key[4:] in run.read(REVIEWS)["cpu"], "unreviewed CPU scope")
        return
    require(any(scope.key == key and state == "reviewed" and len(scope.tasks) == 3
                for scope, state in inventory(jobs)), "missing three-seed review or unsupported scope")


def report(jobs, requested=None):
    from collections import Counter
    items = list(inventory(jobs))
    totals = Counter(state for _, state in items)
    print("[review] metric groups", dict(totals))
    print("[review] CPU scope", ", ".join(sorted(run.read(REVIEWS)["cpu"])))
    for scope, state in items:
        if state == "due":
            print("[review due]", scope.key, *dict.fromkeys(jobs[t][1] for t in scope.tasks))
    print("[review] No promotion for unified probe disagreement, failed gates, ProsQA shortcut, "
          "missing Route B seed-zero traces or CODI OOD summary-only answers.")
    if requested:
        matches = [s for s, state in items if s.key == requested and state == "due"]
        require(len(matches) == 1, "unknown, already reviewed or unfinished measurement")
        scope = matches[0]
        key = scope.key.removeprefix("answer/")
        print(f"[proposal only] {ANSWERS if scope.kind == 'answer' else REVIEWS}")
        print(json.dumps({key: candidate(scope, jobs)}, indent=2, allow_nan=False))



def transitions(jobs, states):
    """Even on a stale log, identify transitions. Emit no records until the full check passes."""
    for task, (old, job) in jobs.items():
        live = states.get(job, "UNKNOWN")
        if old != live:
            print(f"[review] {job} {task} {old} -> {live}")
    for scope in catalog():
        if any(jobs[t][0] != "COMPLETED" for t in scope.tasks) and all(
                states.get(jobs[t][1]) == "COMPLETED" for t in scope.tasks):
            print("[review] finished inputs, refresh and check evidence", scope.key)
