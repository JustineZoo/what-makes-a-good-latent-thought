"""Check source identity, Slurm submission, lineage and release eligibility separately."""
import os
import json
import math
from pathlib import Path
import re
import subprocess

if __package__:
    from . import current_runs as run, results_book as book, replay_panel as panel
else:
    import current_runs as run, results_book as book, replay_panel as panel

from scripts import frozen_eval as frozen, review_metrics as metrics


def output(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=45)


def verify_submission(task, sha, line, body, parent):
    wrapper = frozen.WRAPPER if task in frozen.TASKS else panel.WRAPPER if task in panel.TASKS else run.WRAPPER
    if body.strip() != Path(wrapper).read_text().strip():
        raise ValueError("Slurm script differs from reviewed wrapper")
    if line.split()[-3:] != [wrapper, task, sha]:
        raise ValueError(f"wrong submitted implementation or task for {task}")
    deps = [arg for arg in line.split() if arg.startswith("--dependency")]
    if deps != ([f"--dependency=afterok:{parent}"] if parent else []):
        raise ValueError(f"wrong dependency for {task}")


def verify_files(d, task, job, sha, log):
    run.check_dir(d, sha)
    receipt = run.read(d / f"{task}.json")
    if (receipt["task"], receipt["job"], receipt["implementation"]) != (task, job, sha):
        raise ValueError(f"mismatched receipt for {task}")
    run.require(f"COMPLETE {task} {sha}" in log, f"no successful finish marker for {task}")
    if task.startswith("epoch"):
        run.require(receipt["argv"] == ["dlm.train.train_codi", *run.train_args(task)], "wrong training flags")
        run.require("protocol=v2" in log and "recipe='faithful'" in log and "dtype=torch.bfloat16" in log,
                    f"missing execution metadata for {job}")
        if task.startswith("epoch10-"):
            f = d / "codi_final.pt"
        else:
            f = d / f"{task}.pt"
            if not f.exists():
                f = d / "resume_latest.pt"
        run.require(f.is_file() and f.stat().st_size > 0, f"missing {f}")
        run.require(run.sha_file(f) == receipt["checkpoint"], f"changed {f}")
    expected = expected_artifacts(task)
    run.require(expected <= receipt["artifacts"].keys(), f"missing outputs for {task}")
    if task in frozen.TASKS:
        frozen.verify_outputs(task, receipt)
    elif task.startswith("epoch10-"):
        data = run.read(d / "metrics_ood.json")
        for name in ("svamp", "gsm_hard", "multiarith"):
            validate_metric(data[name], name)
        run.require(run.read(d / "efficiency_bs1.json")["n_samples"] == 200, "short timing")
        verify_scores(d / "preds_test.jsonl", d / "metrics_gsm8k.json", "gsm8k")
    elif task in panel.PANELS:
        run.require(receipt["batch_size"] == 1 and "A100" in receipt["gpu"], "wrong panel device")
        for fam in panel.families(task):
            for ds in panel.splits(task, fam):
                prefix = d / f"{fam}_{ds}"
                verify_scores(prefix.with_suffix(".jsonl"), prefix.with_suffix(".json"), ds)
    elif task.startswith("probe"):
        metrics = run.read(d / "probe_decomposition_eos_fixed.json")
        run.require(metrics["n_examples"] == 1319 and metrics["eos_stop"] is True, "short probe")
    elif task in panel.TIMING:
        data = run.read(d / "timing_panel.json")["per_seed"]
        run.require(set(data) == set(panel.families(task.split("-")[1] + "-0"))
                    and all(set(v) == {"s0","s1","s2"} and all(
                        m["n_samples"] == 200 and 0 < m["ms_per_sample"] < math.inf
                        and 0 < m["mean_kv_kb"] < math.inf for m in v.values()) for v in data.values()),
                    "incomplete timing panel")
    elif task == "replay":
        for fam in panel.REPLAY:
            pair = [verify_scores(d / f"{fam}_bs{b}.jsonl", d / f"{fam}_bs{b}.json", "gsm8k")
                    for b in (1, 32)]
            from types import SimpleNamespace
            if __package__:
                from .replay_matched import paired
            else:
                from scripts.replay_matched import paired
            ex = [SimpleNamespace(question=r["question"], answer=r["gold"]) for r in pair[0]]
            run.require(paired(ex, pair) == run.read(d / f"{fam}_paired.json"), "changed paired results")
    for name, expected in receipt["artifacts"].items():
        run.require(Path(name).name == name, "unsafe receipt filename")
        run.require(run.sha_file(d / name) == expected, f"changed {name}")


def expected_artifacts(task):
    if task in frozen.TASKS:
        return frozen.expected_files(task)
    if task in panel.PANELS:
        return {f"{f}_{ds}.{ext}" for f in panel.families(task)
                for ds in panel.splits(task, f) for ext in ("json", "jsonl")}
    if task == "replay":
        return {f"{f}_bs{bs}.{ext}" for f in panel.REPLAY for bs in (1, 32)
                for ext in ("json", "jsonl")} | {f"{f}_paired.json" for f in panel.REPLAY}
    if task in panel.TIMING:
        return {"timing_panel.json"}
    if task.startswith("probe"):
        return {"probe_decomposition_eos_fixed.json"}
    if task.startswith("epoch10-"):
        return {"metrics_gsm8k.json", "metrics_ood.json", "preds_test.jsonl", "efficiency_bs1.json", "summary.txt"}
    return {"codi_protocol.txt"}


def validate_metric(data, ds):
    n = panel.SIZES[ds]
    acc = data["answer_accuracy"]
    run.require(data["n"] == data.get("n_evaluated", n) == n and type(acc) in (float, int)
                and 0 <= acc <= 1 and abs(acc * n - round(acc * n)) < 1e-7, "invalid full-split accuracy")


def verify_scores(raw, path, ds):
    data = run.read(path)
    validate_metric(data, ds)
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    run.require(len(rows) == data["n"] and all(
        p["idx"] == i and p["question"] and p["gold"] and type(p["answer_correct"]) is bool
        for i, p in enumerate(rows)), "incomplete predictions")
    run.require(sum(p["answer_correct"] for p in rows) == round(data["answer_accuracy"] * data["n"]),
                "prediction count mismatch")
    return rows


def check(text, states=None, source_only=False, staged=False, preparing=False):
    errors = []
    try:
        register, diagnostics = book.check_document(text, preparing)
        history = book.history()
    except (ValueError, IndexError, KeyError, OSError) as exc:
        return [f"[implementation] {exc}"]
    jobs = {t: pair[1] for t, pair in register.items()}
    rows = [(s, j, t) for t, (s, j) in register.items()]
    if staged and output("git", "diff", "--name-only", "--", "dlm", "scripts", "configs",
                         "results_log_archive.md", run.WRAPPER, panel.WRAPPER, frozen.WRAPPER):
        errors.append("[implementation] unstaged source or evidence differs from index")
    errors.extend(check_metric_sources(Path("configs/metric_sources.sha256"), source_only))
    for path, expected in panel.input_hashes().items():
        if not source_only and not Path(path).is_file():
            errors.append(f"[panel] missing input {path}")
        if not re.fullmatch("[0-9a-f]{64}", expected):
            errors.append(f"[panel] invalid digest {path}")
    records = frozen.grade.reviewed(disk=not source_only)
    for task in frozen.TASKS:
        for name, digest in frozen.inputs(task).items():
            run.require(re.fullmatch("[0-9a-f]{64}", digest), f"bad input digest {name}")
            if not source_only:
                run.require(Path(name).is_file(), f"missing frozen input {name}")
    if source_only:
        return errors
    book.saved_panels.check(Path("."), records)
    book.probes.check_disk(Path("."))
    run.require(book.metadata.collect(Path(".")) == run.read(book.metadata.RECORD), "M3 header drift")
    book.budgets.check(Path("."), read_steps=True)
    book.provenance.check_host(Path("."))
    book.recovery.check_host(Path("."))
    from scripts import check_diagnostics
    checked = check_diagnostics.check()
    replay = book.synthetic.collect()
    run.require(replay == run.read(book.synthetic.REPORT), "synthetic replay mismatch")
    pins = {s.split("  ", 1)[1] for s in Path("configs/metric_sources.sha256").read_text().splitlines()}
    run.require(checked | set(replay["files"]) <= pins, "untracked raw diagnostics")
    book.review.check_probe()
    book.evidence.check_disk(book.review.raw_document(text))
    errors.extend(check_headlines(history))
    book.reviewed_answers(register, run.read(metrics.ANSWERS), disk=True, states=states)
    reviews = metrics.approvals(register, disk=True)
    if "data" in reviews["cpu"] and (states or {}).get(metrics.AUDIT_JOB) != "COMPLETED":
        errors.append("[data] recount needs successful Slurm exit")
    if states is None:
        return errors + ["[scheduler] use --check-sacct for a live check or --source-only for structural checks"]
    book.historical.saved(reviews["cpu"], records, states=states)
    for jid, status in diagnostics.items():
        if states.get(jid) != status:
            errors.append(f"[diagnostic] {jid} is {states.get(jid)}")
    if states.get("1154743") != "FAILED":
        errors.append("[historical] partial M3 rescore job 1154743 has unexpected state")
    if states.get("1163022") != "CANCELLED":
        errors.append("[historical] obsolete timing job not cancelled")
    if states.get("1153446") != "COMPLETED":
        errors.append("[historical] incorrect exit status for 1153446")
    if states is not None:
        live = {}
        for line in output("squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%T|%l|%b|%P|%q|%a|%E|%R").splitlines():
            jid, *fields = line.split("|")
            if jid != os.environ.get("SLURM_JOB_ID"):
                live[jid] = fields
        registered = set(re.findall(r"\[(?:PENDING|RUNNING) — (1\d{6})\]", text))
        for jid in registered - set(live):
            errors.append(f"[registration] {jid} absent from squeue")
        for jid in set(live) - registered:
            errors.append(f"[registration] live job {jid} missing")
        for jid in registered - set(jobs.values()):
            if f"[HISTORICAL — {jid}]" not in text or states.get(jid) != "RUNNING":
                errors.append(f"[implementation] unpinned active job {jid}")
        submissions = dict(line.split("|", 1) for line in output(
            "sacct", "-X", "-j", ",".join(jobs.values()), "-nP", "-o", "JobID,SubmitLine%2000").splitlines() if "|" in line)
    pins = {run: run.fingerprint(), panel: panel.fingerprint(), frozen: frozen.fingerprint()}
    for status, jid, task in rows:
        extra = task in panel.TASKS or task in frozen.TASKS
        module = frozen if task in frozen.TASKS else panel if extra else run
        sha = pins[module]
        d = module.directory(task)
        try:
            run.check_dir(d, sha)
            run.require(states.get(jid) == status, f"{jid} is {states.get(jid)}")
            parent = None if extra else jobs.get(run.predecessor(task))
            if status != "COMPLETED":
                actual, limit, gres, part, qos, account, dep, reason = live[jid]
                gpu, hours = ("a100", panel.hours(task)) if module is panel else module.resources(task)
                run.require((actual, limit.lstrip("0"), part, qos, account) == (status, f"{hours}:00:00", "full", "normal", "allaccess")
                            and f"gpu:{gpu}:1" in gres, f"wrong live settings {live[jid]}")
                run.require("DependencyNeverSatisfied" not in reason and "afterany" not in dep, "invalid dependency")
                if parent and states.get(parent) != "COMPLETED":
                    run.require(f"afterok:{parent}" in dep, "missing live parent")
                if status == "PENDING" and not parent:
                    run.require(not d.exists(), f"destination collision {d}")
                run.require(submissions[jid].split()[-3:] == [module.WRAPPER, task, sha], "submission drift")
                body = output("scontrol", "write", "batch_script", jid, "-")
                verify_submission(task, sha, submissions[jid], body, parent)
            elif submissions[jid].split()[-3:] != [module.WRAPPER, task, sha]:
                errors.append(f"[implementation] {jid} stale completed submission")
            if status != "PENDING":
                files = list(Path("logs").glob(f"*_{jid}.out"))
                run.require(len(files) == 1, "ambiguous or missing stdout")
                log = files[0].read_text()
                err = files[0].with_suffix(".err").read_text()
                run.require(not re.search(r"Traceback \(most recent call last\)|OutOfMemoryError|CUDA out of memory|"
                                          r"slurmstepd: error:|\b(?:nan|inf)\b", err + "\n" + log, re.I),
                            "errors or nonfinite values in execution logs")
                run.require(f"IMPLEMENTATION {task} {sha}" in log, f"missing start fingerprint for {jid}")
                dtype = "FP16" if task == frozen.PROBE else "BF16"
                run.require("gpu=" in log and f"dtype={dtype} job={jid}" in log, "wrong device banner")
                if status == "COMPLETED":
                    verify_files(d, task, jid, sha, log)
        except (ValueError, KeyError, OSError, StopIteration, subprocess.SubprocessError) as exc:
            errors.append(f"[implementation] {jid} {task} {exc!r}")
    return errors


def check_metric_sources(manifest, source_only):
    """Compare current raw files with the snapshot used to reconcile the printed cells."""
    paths = set()
    errors = []
    for row in manifest.read_text().splitlines():
        digest, name = row.split("  ", 1)
        p = Path(name)
        if not re.fullmatch("[a-f0-9]{64}", digest) or p in paths or ".." in p.parts or not name.startswith("outputs/"):
            errors.append(f"[metric-evidence] invalid entry {name}")
        paths.add(p)
        if not source_only and (not p.is_file() or run.sha_file(p) != digest):
            errors.append(f"[metric-evidence] missing or changed {name}")
    if not paths:
        errors.append("[metric-evidence] empty source list")
    return errors


def check_headlines(text, outputs=Path("outputs")):
    """Recompute 21 historical test-answer means and training-seed sample SDs."""
    import statistics

    common = {"CoT SFT": "cot", "No-CoT SFT": "nocot", "Token-MTP": "mtp_c5",
              "CoLaR c=5": "colar7", "CoLaR + CA": "colar_ca_b12_4"}
    cot = run.read(outputs / "cot_rescore_fixed_regex/summary.json")["runs"]
    direct = run.read(outputs / "audit_rescores_20261225/nocot_id_summary.json")["runs"]
    nocot = {r["run_name"]: r["test"]["metrics"] for r in direct}
    errors = []
    for task, n in (("gsm8k", 1319), ("prontoqa", 800), ("prosqa", 500)):
        math = task == "gsm8k"
        methods = dict(common, **({"CoLaR c=4": "colar7_c4", "route_b": "route_b"} if math
                                  else {"Route A′": "rap_gen", "route_b": "rb_gen"}))
        table = text.split("### 8." if math else "### 7.", 1)[1].split("\n### ", 1)[0]
        rows = [line.strip("|").split("|") for line in table.splitlines() if line.startswith("| ")
                and (math or line.lower().startswith("| " + task))]
        for label, method in methods.items():
            cells = [row[2] for row in rows if row[int(not math)].lstrip(" *`").startswith(
                "Compute-Aware Codec-Gen" if label == "route_b" else label)]
            if len(cells) != 1:
                errors.append(f"[headline] {task} {label} missing or duplicated")
                continue
            acc = []
            for seed in range(3):
                prefix = "prontoqa_v2" if task == "prontoqa" else task
                key = f"m3_{method}_10ep_s{seed}" if math else f"m3_{prefix}_{method}_15ep_s{seed}"
                if math and method in ("cot", "nocot"):
                    data = cot[key]["test"] if method == "cot" else nocot[key]
                elif method in ("cot", "nocot"):
                    data = run.read(outputs / key / "metrics.json")["test"]
                else:
                    data = run.read(outputs / key / f"metrics_{task}.json")
                run.require(data["n"] == n and data.get("n_evaluated", n) == n, f"wrong denominator {key}")
                acc.append(data["answer_accuracy"] * 100)
            pair = re.match(r"([0-9.]+) ± ([0-9.]+)%", cells[0].lstrip(" *`"))
            if not pair or any(abs(float(x) - y) > .00500001 for x, y in
                               zip(pair.groups(), (statistics.mean(acc), statistics.stdev(acc)))):
                errors.append(f"[headline] {task} {label} disagrees with {acc}")
    return errors


def citation_blockers(text):
    jobs = book.read_register(text)
    pending = sum(state != "COMPLETED" for state, _ in jobs.values())
    reviews = run.read(Path("configs/reviewed_answers.json"))
    reviews = reviews | book.historical.prior_answers(jobs, reviews)
    expected = {(split + "/" + fam) for task in panel.PANELS for fam in panel.families(task)
                for split in panel.splits(task, fam)}
    reasons = []
    if pending:
        reasons.append(f"{pending} registered jobs unfinished")
    if expected - reviews.keys():
        reasons.append(f"{len(expected - reviews.keys())} unreviewed three-seed answer cells")
    remaining = [s for s, state in metrics.inventory(jobs) if state != "reviewed" and s.kind != "answer"]
    if remaining:
        reasons.append(f"{len(remaining)} additional unreviewed metric groups")
    if book.review.UNSCHEDULED in text or "[ARTIFACT]" in book.evidence.section(text) or "[PARTIAL]" in text:
        reasons.append("historical tables still lack full execution evidence")
    if "BLOCKED" in text:
        reasons.append("failed gates, shortcut failures or unresolved replay differences remain")
    if "### Scoring exclusions" in text:
        reasons.append("GSM8K fractional steps and historical logic error labels require separate review")
    return ["[citation] " + reason for reason in reasons]
