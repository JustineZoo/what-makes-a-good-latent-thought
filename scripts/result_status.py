"""Attach review scope without changing the historical extractor pinned to live jobs."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

from scripts import review_metrics as metrics
from scripts import current_runs as run, frozen_eval as frozen, replay_panel as panel, result_evidence as evidence

UNSCHEDULED = "[UNVERIFIED — UNSCHEDULED]"
BLOCKED = "[BLOCKED]"
QUEUED = "[REPLACEMENT QUEUED]"
RUNNING = "[VERIFICATION IN PROGRESS]"
COLUMN = "Review status and scope"
# The historical extractor is pinned to the original measurement block. These
# display corrections round-trip like the generated status column below.
PANEL_NOTES = (
    ("GSM-Symbolic has cross-file order checks only. The intervention files in Table 8e allow "
     "gold-order and baseline checks only.",
     "The [saved panel verification](#saved-panel-verification) checks GSM-Symbolic against the cached split "
     "and links Table 8e interventions to question hashes through the separate baselines."),
    ("Jobs 1145187, 1148980 and 1150940 [ARTIFACT].",
     "Variance jobs 1145187, 1148980 and 1150940 [ARTIFACT]. "
     "See [cache and intervention provenance](#saved-panel-verification)."),
)
PROBE_RECORD = Path("configs/unified_replay.json")
PROBE_METRICS = ("reconstruction_ceiling_lower_bound", "teacher_forced", "free_running")


def probe_record():
    """Read both evaluations, retaining the exact rates before display rounding."""
    d = frozen.directory(frozen.PROBE)
    receipt = run.read(d / "unified.json")
    before = run.read(Path("outputs/track_a_unified_probe/unified_probe_metrics.json"))
    after = {}
    original = {}
    for c in frozen.FACTORS:
        for target, metrics in ((original, before[f"c={c}"]), (after, run.read(d / f"probe{c}.json"))):
            frozen.validate_probe(metrics, c)
            target[str(c)] = [metrics[k]["step_exact_accuracy"] for k in PROBE_METRICS]
    return dict(job=receipt["job"], implementation=receipt["implementation"], original=original, replay=after,
                receipt_sha256=run.sha_file(d / "unified.json"))


def check_probe():
    record = run.read(PROBE_RECORD)
    run.require(probe_record() == record, "probe comparison differs from disk")
    log = Path(f"logs/freeze_unified_{record['job']}.out").read_text()
    run.require("gpu=Tesla V100-PCIE-16GB dtype=FP16" in log and
                "Namespace(task='unified', batch_size=1," in log, "probe execution metadata mismatch")
    d = frozen.directory(frozen.PROBE)
    paths = [d / "unified.json", *(d / f"probe{c}.json" for c in frozen.FACTORS)]
    pins = {s.split("  ", 1)[1] for s in Path("configs/metric_sources.sha256").read_text().splitlines()}
    run.require(all(str(p) in pins for p in paths), "untracked probe artifacts")


def probe_table(jobs):
    data = run.read(PROBE_RECORD)
    status, jid = jobs[frozen.PROBE]
    run.require(jid == data["job"] and status == "COMPLETED" and data["implementation"] == frozen.fingerprint(),
                "recorded probe completion or implementation mismatch")
    lines = ["### Unified probe replay", "",
             f"{BLOCKED} Table 1 still needs reconciliation. Job {jid} completed with exit 0:0. "
             "The frozen replay used a V100 FP16 backbone, FP32 decoder and bs=1. Each score is "
             "mean step exactness over 1,301 nonempty GSM8K traces out of 1,319, with one probe per factor. "
             "The reconstruction scores are lower bounds. Each pair shows original → replay. "
             "The [CPU width comparison](#probe-width-comparison) quantifies the reconstruction gap "
             "and residual differences. The original batch and dtype remain unverified. Teacher-forced and free-running "
             "differences still require an independent comparison.", "",
             "Compare `outputs/track_a_unified_probe/unified_probe_metrics.json` with "
             "`outputs/review_frozen_unified/` and the [unrounded rates](configs/unified_replay.json).", "",
             "| Factor | Review status and scope | Reconstruction | Teacher-forced | Free-running |",
             "| --- | --- | --- | --- | --- |"]
    for c in frozen.FACTORS:
        pairs = zip(data["original"][str(c)], data["replay"][str(c)], strict=True)
        cells = [f"{evidence.rate(old):.2%} → {evidence.rate(new):.2%}" for old, new in pairs]
        run.require(len(cells) == 3, "missing probe measure")
        lines.append(f"| {c} | {BLOCKED} · TF and FR unresolved | " + " | ".join(cells) + " |")
    return lines + [""]


def work(jobs, tasks, scope):
    """Show all producing jobs for this scope, including partially completed cohorts."""
    states = defaultdict(list)
    for task in dict.fromkeys(tasks):
        if task not in jobs:
            return f"{UNSCHEDULED} {scope}"
        state, jid = jobs[task]
        states[state].append(jid)
    run.require(states and set(states) <= {"PENDING", "RUNNING", "COMPLETED"}, "invalid replay assignment")
    if set(states) == {"COMPLETED"}:
        return f"{scope} {metrics.DUE} " + ", ".join(states["COMPLETED"])
    labels = {"PENDING": QUEUED, "RUNNING": RUNNING, "COMPLETED": "completed input"}
    return scope + " " + " · ".join(labels[s] + " " + ", ".join(ids) for s, ids in states.items())


def scoped(jobs, decisions, family, kinds, tasks, label, split=None):
    """Retire only the reviewed measure. Preserve separate producers for other splits."""
    accepted = set(decisions.get("metrics", {})) | {"answer/" + k for k in decisions.get("answers", {})}
    scopes = [s for s in metrics.catalog() if s.family == family and s.kind in kinds
              and (s.split != "prontoqa" if split is None else s.split == split)]
    if not any(s.key in accepted for s in scopes):
        return work(jobs, tasks, label)
    pieces = []
    for s in scopes:
        name = f"{s.split} {s.kind}"
        pieces.append(f"{metrics.LINK} {name}" if s.key in accepted else work(jobs, s.tasks, name))
    return "<br>".join(pieces)


def row_status(jobs, heading, header, cells, decisions=None):
    decisions = decisions or {}
    cpu = decisions.get("cpu", {})
    first, second = header[:2]
    label = cells[0].split(" ", 1)[0].strip("`")
    if first == "Compression":
        if jobs[frozen.PROBE] == ("COMPLETED", run.read(PROBE_RECORD)["job"]):
            return f"{BLOCKED} [TF and FR mismatch](#unified-probe-replay) · [width comparison](#probe-width-comparison)"
        return work(jobs, [frozen.PROBE], "probe")
    if "prosqa" in label.lower():
        return f"{BLOCKED} shortcut failure"
    if first == "Codec":
        if "FAIL" in cells[-1]:
            return f"{BLOCKED} dev gate failed"
        tasks = [t for t in frozen.TASKS for g in frozen.groups(t)
                 if any(p.parent.name == label for p in frozen.paths(t, g)[1:2])]
        if tasks:
            group = next(g for g in frozen.groups(tasks[0])
                         if any(p.parent.name == label for p in frozen.paths(tasks[0], g)[1:2]))
            cohort = [t for t in frozen.TASKS if group in frozen.groups(t)]
            if len(cohort) > 1 and all(jobs[t][0] == "COMPLETED" for t in tasks):
                tasks = cohort
            return scoped(jobs, decisions, group, {"gate", "ceiling"}, tasks, "ceilings")
    if first == "Run prefix":
        traces = second == "Test ceiling"
        tasks = [t for t in frozen.TASKS if label in frozen.groups(t)]
        if tasks:
            if traces and len(frozen.paths(tasks[0], label)) == 1:
                return f"{UNSCHEDULED} EOS execution · [score logs checked](#eos-probe-evidence)"
            scope = "codec traces" if traces else "answers, #L and parse counts"
            status = scoped(jobs, decisions, label, {"trace"} if traces else {"frozen", "length"}, tasks, scope)
            if "ms/ex" in header and cells[-2] != "—":
                status += f"<br>{UNSCHEDULED} timing and KV"
            return status
        if label.startswith("m3_"):
            logic = label.startswith("m3_prontoqa_v2_")
            ds = "prontoqa" if logic else "gsm8k"
            family = label.removeprefix("m3_prontoqa_v2_" if logic else "m3_").removesuffix(
                "_15ep" if logic else "_10ep")
            panels = [f"{ds}-{s}" for s in range(3)]
            run.require(family in panel.families(panels[0]), f"unknown M3 family {label}")
            if traces:
                if family not in ("route_b", "rap_gen", "rb_gen"):
                    return f"{UNSCHEDULED} EOS execution · [score logs checked](#eos-probe-evidence)"
                tasks = [t for t in panels if ds in panel.splits(t, family)]
                status = scoped(jobs, decisions, family, {"trace"}, tasks, "codec traces", ds)
                if len(tasks) < 3:
                    status += f"<br>{UNSCHEDULED} seed 0 traces"
                return status
            tasks = panels.copy()
            if not logic and family in panel.REPLAY:
                tasks.insert(0, "replay")
            scope = "test" if logic else "test, OOD and parse counts"
            if cells[2] != "—":
                scope += " and #L"
            split = ds if logic else None
            status = scoped(jobs, decisions, family, {"answer", "length"}, tasks, scope, split)
            status += "<br>" + scoped(jobs, decisions, family, {"timing"}, ["timing-" + ds], "timing and KV", ds)
            if not logic:
                status += f"<br>{UNSCHEDULED} GSM-Symbolic execution · [grades checked](#saved-panel-verification)"
            return status
        run.require(label in evidence.EXTRA, f"unmapped run {label}")
    if first == "System":
        if "bbh" in cpu:
            if heading.startswith("### Frozen BBH"):
                return metrics.CURRENT + " frozen weights only"
            return f"{UNSCHEDULED} original run · [separate CPU replay](#frozen-bbh-replay)"
        return f"{UNSCHEDULED} independent replay only"
    if heading.startswith("### 3."):
        if first == "Split" and "data" in cpu:
            return metrics.LINK + " step recount"
        return f"{UNSCHEDULED} " + ("configured targets only" if first == "Phase" else "recount matched")
    if "recounts" in cpu:
        if first == "Split" and second == "Files":
            if label == "symbolic":
                return f"{UNSCHEDULED} execution · [inputs and grades checked](#saved-panel-verification)"
            return f"{UNSCHEDULED} execution · decisions recounted"
        if heading.startswith("### 8e."):
            what = "tensor shares" if second == "n by seed" else "paired grades"
            return f"{UNSCHEDULED} execution · [{what} checked](#saved-panel-verification)"
        if heading.startswith(("### 8c.", "### 8d.", "### 8f.")):
            return f"{UNSCHEDULED} diagnostic · [scope of recount](#claim-ledger)"
    if first == "Split" and second == "Files":
        return f"{UNSCHEDULED} rescoring only"
    if first == "Generator":
        return f"{UNSCHEDULED} flow pilot"
    if heading.startswith("### 8") or label in evidence.EXTRA or first == "Codec":
        return f"{UNSCHEDULED} diagnostic"
    raise ValueError(f"unmapped measurement {heading} {label}")


def annotate(text, jobs, decisions=None):
    """Insert one generated column into every measurement table. Preserve the raw cells."""
    result, heading, header = [], "", None
    for line in text.splitlines(keepends=True):
        if line.startswith("### "):
            heading = line.strip()
        if not line.startswith("| "):
            header = None
            for previous, current in PANEL_NOTES:
                line = line.replace(previous, current)
            if line.startswith(("**prontoqa_v2**", "**prosqa**")):
                line = (BLOCKED if line.startswith("**prosqa") else UNSCHEDULED) + " " + line
            result.append(line)
            continue
        cells = [x.strip() for x in line.split("|")[1:-1]]
        if header is None:
            header, status = cells, COLUMN
        elif cells[0] == "---":
            status = "---"
        else:
            status = row_status(jobs, heading, header, cells, decisions)
            label = cells[0].split(" ", 1)[0].strip("`")
            if (header[0] == "Run prefix" and header[1] != "Test ceiling"
                    and label in (decisions or {}).get("saved", ())):
                status += "<br>[Saved grades only](#grading-saved-answers)"
        left, right = line.split(" | ", 1)
        result.append(f"{left} | {status} | {right}")
    return "".join(result)


def raw_document(text=None):
    """Recover the exact signed measurement block for the pinned historical verifier.

    check_document independently regenerates the removed labels and compares the full document.
    """
    if text is None:
        text = Path("results_log.md").read_text()
    block = evidence.section(text)
    raw, labeled = [], False
    for line in block.splitlines(keepends=True):
        if not line.startswith("| "):
            labeled = False
            for previous, current in PANEL_NOTES:
                line = line.replace(current, previous)
            line = re.sub(r"^\[(?:BLOCKED|UNVERIFIED — UNSCHEDULED)\] (?=\*\*(?:prosqa|prontoqa_v2)\*\*)", "", line)
        else:
            labeled = labeled or f" | {COLUMN} | " in line
            if labeled:
                first, _, rest = line.split(" | ", 2)
                line = first + " | " + rest
        raw.append(line)
    return text.replace(block, "".join(raw))
