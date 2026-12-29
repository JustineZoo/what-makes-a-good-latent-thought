"""Verify specific saved calculations independently of how the model was executed."""
from pathlib import Path
import re
import statistics

from scripts import current_runs as run, review_metrics as m, regrade_records as grade, result_evidence as ev
from scripts.current_runs import require

REVIEWS = Path("configs/historical_reviews.json")
LOGS = {"1149504": "cot_rescore_fix", "1160062": "v100_rescores", "1156580": "rescore_p34"}
CALC = "[VERIFIED — CALCULATION ONLY]"


def paths(job):
    return [Path(f"logs/{LOGS[job]}_{job}.{ext}") for ext in ("out", "err")]


def sources():
    """Explicit successful producers only. A resume-skip does not transfer provenance."""
    for split, suffix in (("validation", "validation"), ("test", "test"),
                          ("svamp", "ood_svamp"), ("multiarith", "ood_multiarith")):
        yield "1149504", "m3_cot_10ep", split, 3, f"{grade.COT}/{{run}}/preds_{suffix}.jsonl"
    for split in ("svamp", "multiarith"):
        yield "1160062", "m3_nocot_10ep", split, 3, f"{grade.DIRECT}/{{run}}/preds_{split}.jsonl"
    for family in (*ev.C1, *ev.M1, *ev.M2, *ev.EXTRA):
        triple = family in ev.C1 or (family in ev.M2 and ev.M2[family] in (None, 6))
        yield "1156580", family, "gsm_hard", 3 if triple else 1, grade.BASE + "/gsm_hard/{run}/preds_gsm_hard.jsonl"


def check_line(log, job, r):
    name, split = r["run"], r["split"]
    if job == "1149504":
        prefix = f"[{name} {name[-2:]}] "
        field = dict(validation="val", test="test", svamp="SVAMP", multiarith="MA")[split]
    elif job == "1160062":
        prefix = f"[nocot-ood {name} {split}] n={r['n']} "
        field = "new"
    else:
        prefix, field = f"[gsm_hard {name}] ", "dec"
    hits = [line for line in log.splitlines() if line.startswith(prefix)]
    require(len(hits) == 1 and f" {field}={100*r['saved']/r['n']:.2f}%" in hits[0],
            f"missing or inconsistent direct score for {name} {split}")


def saved(cpu, records, *, states=None):
    pins = run.read(REVIEWS)["logs"]
    require(set(pins) == set(LOGS) and all(re.fullmatch("[0-9a-f]{64}", p) for p in pins.values()),
            "missing transcript pin")
    require(cpu["recounts"]["source"] == m.cpu_pin("recounts"), "missing or stale grader approval")
    logs = {}
    if states is not None:
        for job, pin in pins.items():
            require(states.get(job) == "COMPLETED", f"unsuccessful producer {job}")
            require(m.source_pin(paths(job)) == pin, f"changed transcript {job}")
            logs[job] = paths(job)[0].read_text()
        require(run.read(Path("outputs") / grade.COT / "summary.json")["dtype"] == "bf16", "wrong CoT dtype")
    groups = {}
    for job, family, split, count, pattern in sources():
        rows = []
        for seed in range(count):
            name = f"{family}_s{seed}"
            r = records[pattern.format(run=name)]
            require((r["run"], r["split"], r["n"], r["examples"]) ==
                    (name, split, grade.SIZES[split], grade.ORDER[split]) and
                    r["strict"] is (split == "gsm_hard") and
                    0 <= r["correct"] <= r["parsed"] <= r["n"], f"wrong cohort {name} {split}")
            if states is not None:
                check_line(logs[job], job, r)
            rows.append(r)
        groups[f"saved/{split}/{family}"] = (job, rows)
    return groups


def controls(cpu):
    if "bbh" not in cpu:
        return []
    require(cpu["bbh"]["source"] == m.cpu_pin("bbh"), "stale BBH approval")
    data = run.read(m.bbh.REPORT)
    lines = ["### BBH control comparisons", "",
             f"{CALC} From the [frozen BBH replay](#frozen-bbh-replay) on CPU FP32. "
             "Each difference subtracts the named control from C3a T=1 using unrounded final-state counts "
             "over three checkpoints and three evaluation seeds per depth (2,048 examples per batch). "
             "The same examples recur across checkpoints. These descriptive percentage-point differences "
             "do not establish significance, equal training budgets or a mechanism.", ""]
    for d in ("4", "8"):
        def total(label):
            trials = data["scores"][label][d]
            require(len(trials) == 3 and all(len(row) == 3 and all(type(x) is int and 0 <= x <= 2048
                    for x in row) for row in trials), "incomplete BBH comparison")
            return sum(map(sum, trials))
        base = total("C3a T=1")
        deltas = [f"{label} {100*(base-total(label))/(9*2048):+.2f} pp"
                  for label in ("AR", "Larger head", "Two passes")]
        lines.append(f"- Depth {d}, " + ", ".join(deltas) + ".")
    recon = data["reconstruction"]
    counts = []
    for d in ("1", "2", "4", "8"):
        require(len(recon[d]) == 3 and all(type(x) is int and 0 <= x <= 2048 for x in recon[d]),
                "incomplete reconstruction")
        counts.append(f"depth {d} {sum(recon[d]):,}/6,144")
    return lines + ["", "Encoding and decoding the gold answer with the shared autoencoder gives "
                    + ", ".join(counts) + ". Each evaluation batch counts once. "
                    "This checks the final five-object state only.", ""]


def ledger(groups):
    lines = ["### Grading saved answers", "",
             f"{CALC} Accuracy of the [saved strings](configs/recorded_predictions.json) under the "
             "[current grader](scripts/regrade_records.py). The CPU check covers the split, ordered questions "
             "and gold labels, parsed counts, correctness and arithmetic. It cannot establish which source "
             "generated answers, training fidelity, gate passage or bs=1 equivalence. "
             "See the replacement register for scheduled evaluations.", "",
             "Rows give correct and parsed totals in file order s0, s1, s2. Accuracy includes all n examples "
             "per file, counting parse failures as wrong. Three-file means use sample SD across the three labeled seeds "
             "(ddof=1). Single-file s0 pilots have no spread. GSM-Hard uses exact Decimal equality. "
             "Other splits use the task Decimal tolerance. See [changed decisions](#saved-prediction-checks).", "",
             "- 1149504, CoT, A100, BF16 from `outputs/cot_rescore_fixed_regex/summary.json`, batch unverified.",
             "- 1160062, No-CoT, V100 FP16 bs=32, `outputs/audit_rescores_v100_20261227/nocot_ood/`.",
             "- 1156580, GSM-Hard, A100 MIG 3g.40gb BF16 bs=32, `outputs/audit_rescores_20261225/gsm_hard/`. "
             "Excluded M3 files reused after failed job 1154743. Only directly logged scores qualify.", "",
             "| Run prefix | Split | Job | n per file | Correct | Parsed | Accuracy (%) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for key, (job, rows) in groups.items():
        _, split, family = key.split("/")
        n = rows[0]["n"]
        rates = [100*r["correct"]/n for r in rows]
        label = f"`{family}`"
        if family in ev.EXTRA:
            label += " [POST-PLAN EXTENSION]"
        value = (f"{statistics.mean(rates):.2f} ± {statistics.stdev(rates):.2f}" if len(rows) == 3 else
                 f"{rates[0]:.2f} (s0 pilot)")
        correct, parsed = (", ".join(str(r[k]) for r in rows) for k in ("correct", "parsed"))
        lines.append(f"| {label} | {split} | {job} | {n} | {correct} | {parsed} | {value} |")
    return lines + [""]


def archive_dir(job):
    require(re.fullmatch(r"1\d{6}", job), "invalid historical job")
    return Path("outputs/review_archive") / job


def prior_answers(jobs, current, *, states=None):
    """Accept an earlier full M3 panel under the same execution contract, independent of Git HEAD."""
    data = run.read(REVIEWS)
    require(set(data) == {"logs", "executions"}, "unknown historical evidence")
    reviews = data["executions"]
    allowed = {s.key.removeprefix("answer/"): s for s in m.catalog()
               if s.kind == "answer" and set(s.tasks) <= set(m.panel.PANELS)}
    require(reviews.keys() <= allowed.keys() and not reviews.keys() & current.keys(),
            "unsupported or duplicate historical execution")
    bound = {}
    for key, records in reviews.items():
        scope = allowed[key]
        require(len(records) == 3, "incomplete historical panel")
        producers = {}
        for task, record in zip(scope.tasks, records, strict=True):
            job = record["job"]
            archive_dir(job)
            require(job not in {j for _, j in jobs.values()} and bound.setdefault(job, task) == task,
                    "historical producer collision")
            producers[task] = ("COMPLETED" if states is None else states.get(job), job)
        m.check_record(scope, producers, records, disk=False)
        if states is not None:
            for i, record in enumerate(records):
                check_execution(scope, i, record)
    return reviews


def check_execution(scope, seed, record):
    from scripts import verify_current as verify
    task, job, sha = scope.tasks[seed], record["job"], record["implementation"]
    d = archive_dir(job)
    receipt = d / f"{task}.json"
    require(run.sha_file(receipt) == record["receipt_sha256"], "changed historical receipt")
    gpu = run.read(receipt)["gpu"]
    files = list(Path("logs").glob(f"*_{job}.out"))
    require(len(files) == 1, "ambiguous historical log")
    log = files[0].read_text()
    err = files[0].with_suffix(".err").read_text()
    banner = f"IMPLEMENTATION {task} {sha} gpu={gpu} dtype=BF16 job={job}"
    args = f"Namespace(task={task!r}, batch_size=1, model_name={run.MODEL!r})"
    require(log.splitlines().count(banner) == 1 and args in log.splitlines() and
            not re.search(r"Traceback|OutOfMemoryError|CUDA out of memory|slurmstepd: error:|\b(nan|inf)\b",
                          log + "\n" + err, re.I), "missing or invalid historical launch")
    submission = verify.output("sacct", "-X", "-j", job, "-nP", "-o", "SubmitLine%2000")
    require(len(submission.splitlines()) == 1 and
            submission.split()[-3:] == [m.panel.WRAPPER, task, sha], "wrong historical submission")
    verify.verify_files(d, task, job, sha, log)
    require(m.measure(scope, seed, directory=d) == {k: record[k] for k in ("correct", "parsed")},
            "historical answers differ from disk")
