"""Check source identity, Slurm submission, lineage and release eligibility separately."""
import os
from pathlib import Path
import re
import subprocess

if __package__:
    from . import current_runs as run
else:
    import current_runs as run

RECORD = re.compile(r"^- \[(PENDING|RUNNING|COMPLETED) — (1\d{6})] `current/([a-z0-9-]+)`$", re.M)
PIN = re.compile(r"^Implementation SHA-256 `([0-9a-f]{64})`$", re.M)


def output(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=45)


def verify_submission(task, sha, line, body, parent):
    if body.strip() != Path(run.WRAPPER).read_text().strip():
        raise ValueError("Slurm script differs from reviewed wrapper")
    if line.split()[-3:] != [run.WRAPPER, task, sha]:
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
        if task.startswith("epoch10-"):
            run.require(run.sha_file(f) == receipt["checkpoint"], f"changed {f}")
    for name, expected in receipt["artifacts"].items():
        run.require(run.sha_file(d / name) == expected, f"changed {name}")


def check(text, states=None, source_only=False, staged=False):
    errors = []
    for i, line in enumerate(text.splitlines(), 1):
        for tag in re.findall(r"\[(?:PENDING|RUNNING)\b[^\]]*\]", line, re.I):
            if not re.fullmatch(r"\[(?:PENDING|RUNNING) — 1\d{6}\]", tag):
                errors.append(f"[registration] L{i} use an explicit job or BLOCKED / UNSCHEDULED")
        if re.search(r"\[(?:CURRENT|CERTIFIED)\]", line, re.I):
            errors.append(f"[implementation] L{i} unbound certification, require job-specific evidence")
    pins = PIN.findall(text)
    if pins != [run.fingerprint()]:
        errors.append("[implementation] absent or stale source pin")
        return errors
    sha = pins[0]
    if staged and output("git", "diff", "--name-only", "--", "dlm", "scripts", run.WRAPPER):
        errors.append("[implementation] unstaged source differs from index")
    if "## Current Queue Snapshot" in text:
        manifest = Path("configs/metric_sources.sha256")
        errors.extend(check_metric_sources(manifest, source_only))
        if not source_only:
            errors.extend(check_headlines(text))
        pin = run.sha_file(manifest)
        if f"Metric sources SHA-256 `{pin}`" not in text:
            errors.append("[metric-evidence] missing or changed manifest pin")
    rows = RECORD.findall(text)
    jobs = {task: jid for _, jid, task in rows}
    if set(jobs) != set(run.TASKS) or len(set(jobs.values())) != len(rows) or len(rows) != len(run.TASKS):
        return errors + ["[implementation] incomplete cohort, duplicate or unknown task"]
    if source_only:
        return errors
    if states is not None:
        live = {}
        for line in output("squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%T|%l|%b|%P|%q|%a|%E|%R").splitlines():
            jid, *fields = line.split("|")
            if jid != os.environ.get("SLURM_JOB_ID"):
                live[jid] = fields
        registered = set(re.findall(r"\[(?:PENDING|RUNNING) — (1\d{6})\]", text))
        for jid in set(live) - registered:
            errors.append(f"[registration] live job {jid} missing")
        for jid in registered - set(jobs.values()):
            if f"[HISTORICAL — {jid}]" not in text or states.get(jid) != "RUNNING":
                errors.append(f"[implementation] unpinned active job {jid}")
        submissions = dict(line.split("|", 1) for line in output(
            "sacct", "-X", "-j", ",".join(jobs.values()), "-nP", "-o", "JobID,SubmitLine%2000").splitlines() if "|" in line)
    for status, jid, task in rows:
        d = run.directory(task)
        try:
            run.check_dir(d, sha)
            if states is None:
                continue
            run.require(states.get(jid) == status, f"{jid} is {states.get(jid)}")
            parent = jobs.get(run.predecessor(task))
            if status != "COMPLETED":
                actual, limit, gres, part, qos, account, dep, reason = live[jid]
                gpu, hours = run.resources(task)
                run.require((actual, limit.lstrip("0"), part, qos, account) == (status, f"{hours}:00:00", "full", "normal", "allaccess")
                            and f"gpu:{gpu}:1" in gres, f"wrong live settings {live[jid]}")
                run.require("DependencyNeverSatisfied" not in reason and "afterany" not in dep, "invalid dependency")
                if parent and states.get(parent) != "COMPLETED":
                    run.require(f"afterok:{parent}" in dep, "missing live parent")
                body = output("scontrol", "write", "batch_script", jid, "-")
                verify_submission(task, sha, submissions[jid], body, parent)
            if status != "PENDING":
                log = next(Path("logs").glob(f"*_{jid}.out")).read_text()
                run.require(f"IMPLEMENTATION {task} {sha}" in log, f"missing start fingerprint for {jid}")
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
