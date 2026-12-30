"""Render active cells from the job register. No free-text result assertions."""
from __future__ import annotations

import hashlib
import statistics
from pathlib import Path
import re

if __package__:
    from . import current_runs as run, replay_panel as panel, result_evidence as evidence
else:
    import current_runs as run, replay_panel as panel, result_evidence as evidence

from scripts import review_metrics as metrics, historical_review as historical
from scripts import check_saved_panels as saved_panels
from scripts import check_probe_evidence as probes, check_replay_metadata as metadata
from scripts import check_m3_budgets as budgets
from scripts import check_provenance as provenance
from scripts import check_score_recovery as recovery
from scripts import frozen_eval as frozen, check_synthetic as synthetic, result_status as review

CURRENT = tuple(t for t in run.TASKS if t != "timing")
HISTORY = "72a2f496e4f1ec5d0106628ed700ca3172ef3f83218fc03afa45647a6f81593d"
MARK = "## Pre-certification snapshot 1624a13"
DIAGNOSTICS = {"1162832": "KD off", "1162833": "lower learning rate"}
ROW = re.compile(r"^- \[(PENDING|RUNNING|COMPLETED) — (1\d{6})\] `(current|panel|frozen)/([a-z0-9-]+)`$", re.M)
METHODS = {"cot": "CoT SFT", "nocot": "No-CoT SFT", "mtp_c5": "Token-MTP c=5",
           "colar_ca_b12_4": "CoLaR + CA 12/4", "colar7": "CoLaR c=5", "colar7_c4": "CoLaR c=4",
           "route_b": "Compute-Aware Codec-Gen", "rb_gen": "Compute-Aware Codec-Gen",
           "rap_gen": "Local codec R=5"}


def history():
    archive = Path("results_log_archive.md").read_text()
    original = archive.split(MARK + "\n", 1)[1].split("\n# Results Log\n", 1)[1]
    old = "# Results Log\n" + original.split("\n<!-- end snapshot 1624a13 -->", 1)[0]
    run.require(hashlib.sha256(old.encode()).hexdigest() == HISTORY, "archived claims changed")
    return old


def read_register(text, preparing=False):
    rows = ROW.findall(text)
    mapping = {task: (status, jid) for status, jid, _, task in rows}
    run.require(len(rows) == len(mapping) == len({r[1] for r in rows}), "duplicate task or job")
    ids = frozen.registration()
    run.require(all(mapping.get(k, (None, None))[1] == v for k, v in ids.items()), "missing frozen replay")
    core = set(mapping) - set(ids)
    run.require(core == set(CURRENT + panel.TASKS) or (preparing and core == set(CURRENT)), "unregistered or missing work")
    run.require(not set(DIAGNOSTICS).intersection(jid for _, jid in mapping.values()), "diagnostic substitution")
    return mapping


def reviewed_answers(jobs, reviews, *, disk, states=None):
    """Require an explicit review bound to all three receipts, then recompute the answer cell."""
    rows = []
    allowed = {s.key.removeprefix("answer/"): s for s in metrics.catalog() if s.kind == "answer"}
    run.require(not disk or states is not None or not run.read(historical.REVIEWS)["executions"],
                "missing historical accounting")
    prior = historical.prior_answers(jobs, reviews, states=states if disk else None)
    for key, seeds in sorted((reviews | prior).items()):
        run.require(key in allowed, "unregistered answer scope")
        scope = allowed[key]
        if key not in prior:
            metrics.check_record(scope, jobs, seeds, disk)
        split, family, n = scope.split, scope.family, scope.n
        sources, values, parsed = [], [], []
        for seed, review in enumerate(seeds):
            task = scope.tasks[seed]
            name = f"{family}_bs1" if task == "replay" else f"{family}_{split}"
            _, d = scope.source(seed)
            jid, total, count = review["job"], review["correct"], review["parsed"]
            if key in prior:
                d = historical.archive_dir(jid)
            values.append(total)
            parsed.append(str(count))
            sources.append(f"{jid} `{d}/{name}.jsonl`")
        pct = [v * 100 / n for v in values]
        rows.append(f"| [VERIFIED — CURRENT] {split} | {METHODS[family]} | "
                    f"{statistics.mean(pct):.2f} ± {statistics.stdev(pct):.2f}% (ddof=1, training-seed SD) | "
                    f"{', '.join(map(str, values))} / {n} | {', '.join(parsed)} / {n} | {', '.join(sources)} |")
    return rows


def rescore(path, split, n):
    """Regrade raw strings, independent of saved correctness flags and summary numbers."""
    import json
    from dlm.eval.gsm8k_metrics import extract_final_answer_text, parse_decimal, score_prediction
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    run.require(len(rows) == n, "wrong test denominator")
    total = parsed = 0
    for i, row in enumerate(rows):
        if "pred_text" in row:
            text = row["pred_text"]
        else:
            answer = row["raw_pred"].strip().strip("#").strip()
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
            elif "####" in answer:
                answer = answer.split("####")[-1].strip()
            text = f"#### {answer}"
        correct = score_prediction(text, [], row["gold"], answer_only=True).answer_correct
        run.require(row["idx"] == i and row["answer_correct"] is correct, "inconsistent prediction")
        total += int(correct)
        if split == "prontoqa":
            parsed += int(bool(re.search(r"(?i)\b(?:true|false)\.?\s*$", text)))
        else:
            parsed += int(parse_decimal(extract_final_answer_text(text)) is not None)
    return total, parsed


def offline_ledger():
    from scripts import check_offline_results as offline
    record = run.read(offline.RECORD)
    run.require(record["source"] == offline.source(), "stale offline evidence or implementation")
    data, padding = record["evidence"], record["padding"]
    run.require(data["manifest"] == run.sha_file(Path("configs/metric_sources.sha256")), "offline manifest drift")
    counts = data["counts"]
    logic = data["datasets"]
    run.require(logic["prontoqa"]["shortcut_free"] is True and logic["prosqa"]["shortcut_free"] is False,
                "review shortcut conclusion")
    factors = [padding[str(c)] for c in frozen.FACTORS]
    changes = sum(len(x["score_changes"]) for x in factors)
    prefixes = sum(len(x["prefix_changes"]) for x in factors)
    run.require(changes > 0 and all(x["batch_matches"] == 8 and x["score_changes"] == x["after_trimming"]
                                 for x in factors), "review padding conclusion")
    total = 8 * len(factors)
    return ["### Offline evidence review", "",
            "The [offline checks](docs/codi_protocol.md#offline-evidence-review) use the "
            "[recorded inputs and results](configs/offline_review.json). The checks cover historical files "
            "including diagnostic and superseded experiments. They grant no training, execution or queue approval.", "",
            f"- [VERIFIED — CALCULATION ONLY] Checked {data['files']} file hashes and "
            f"{counts['score summaries']} score summaries for full denominators, integer answer counts and error totals. "
            f"Regraded {counts['non-CODI samples'] + counts['CODI samples']:,} saved examples, five per selected "
            "summary, including repeated inputs. Agreement on this subset cannot establish full prediction parity.",
            f"- The recorded dev step threshold of 95% gives {counts['gate pass']} passing and "
            f"{counts['gate fail']} failing codec gates. Checked step and problem denominators for "
            f"{counts['generator traces']} generator traces and {counts['EOS probes']} EOS probe summaries. "
            "This checks consistency of reported rates, without re-decoding those traces.",
            f"- Recomputed elapsed milliseconds per example and theoretical KV storage for "
            f"{counts['panel timing records'] + counts['standalone timing records']} timing records "
            f"(200 examples each), including sample SD across seeds (ddof=1) for {counts['timing cohorts']} "
            "three-seed non-CODI panels. GPU synchronization and matched execution remain unverified.",
            "- [VERIFIED — DATA CHECK ONLY] Local train, validation and test questions were disjoint within "
            "each logic dataset. The strongest tested prompt heuristic scored "
            f"{logic['prontoqa']['best']:.3%} on ProntoQA v2 (n={logic['prontoqa']['counts']['test']}) and "
            f"{logic['prosqa']['best']:.2%} on ProsQA (n={logic['prosqa']['counts']['test']}). "
            "ProsQA remains blocked. Passing the tested heuristics cannot exclude other shortcuts.", "",
            f"**Table 1 padding sensitivity control.** On the same first eight nonempty GSM8K test traces "
            f"at each of four compression factors, changing only padded width at bs=1 changed the decoded prefix "
            f"in {prefixes}/{total} comparisons and the step score in {changes}/{total}. Trimming the output "
            "left the same score differences. Padded single-example token IDs matched the corresponding bs=8 "
            "batch in every case. The CPU diagnostic uses frozen tied embeddings, FP16 input compression and "
            "FP32 decoding. See the [full reconstruction check](#probe-width-comparison) below.", ""]


def metadata_ledger():
    data = run.read(metadata.RECORD)
    run.require(data["source"] == metadata.source(), "stale checkpoint metadata")
    expected = {"adapter": [], "missing": [], "gsm8k": [], "prontoqa": []}
    for t in panel.PANELS:
        for family in panel.families(t):
            kind = "adapter" if family in ("cot", "nocot") else t.split("-")[0]
            if (t, family) == ("gsm8k-0", "mtp_c5"):
                kind = "missing"
            expected[kind].append(t + "/" + family)
    run.require(data["fields"] == expected, "changed M3 metadata coverage")
    return ["### M3 checkpoint headers", "",
            "[VERIFIED — METADATA ONLY] The [header check](scripts/check_replay_metadata.py) found both LoRA "
            "matrices for all seven target projections in all 16 layers of each of the 42 non-CODI "
            "[replay inputs](configs/replay_metadata.json). The configurations specify rank 128 and alpha 32. "
            "The 12 CoT and No-CoT adapters expose saved shapes and configuration. See the "
            "[training records](#m3-training-budgets) for their budgets and seeds.", "",
            "All 30 other configurations match their seed and output path, effective batch 256 and LR 0.0001. "
            "GSM8K specifies ten epochs, microbatch 4 and evaluation batch 32. ProntoQA specifies 15 epochs, "
            "microbatch 2 and evaluation batch 16. GSM8K Token-MTP seed 0 lacks the dataset field. "
            "The [replay loader](scripts/replay_panel.py#L140-L145) requires its specific full-file hash. "
            "The nine codec links match their pinned validation gate files. This inspection covers saved "
            "metadata only. Full weight integrity, split identity and historical code still need independent checks.", ""]


def budget_ledger():
    data = run.read(budgets.RECORD)
    run.require(data["source"] == budgets.source(), "stale M3 budget check")
    # Bind the reviewed counts and rescore attribution even during source-only regeneration.
    run.require(run.sha_file(budgets.RECORD) == "f2246ff1c225318546647b648e1d6c80c1e70ec7198025c340a3fd9f3adcf769",
                "M3 budget evidence needs review")
    counts = data["counters"]
    names = {directory.name for _, _, directory, _ in budgets.paths()}
    run.require(names == counts.keys() == data["chains"].keys(), "incomplete M3 budget review")
    rows = []
    for task, label, epochs, nominal in (("gsm8k", "GSM8K", 10, 15070), ("prontoqa", "ProntoQA v2", 15, 540)):
        gaps = [nominal - counts[d.name]["adam"] for t, _, d, _ in budgets.paths() if t.startswith(task)]
        short = [g for g in gaps if g > 0]
        rows.append(f"- **{label}** reached {epochs} epochs and {nominal:,} nominal updates per run. "
                    f"In {len(short)} of {len(gaps)} runs, Adam recorded {min(short)}–{max(short)} fewer steps.")
    return ["### M3 training budgets", "",
            "[VERIFIED — METADATA ONLY] All 42 non-CODI runs selected for replay from Tables 7–8 reached their scheduled "
            "epochs. The [per-seed record](configs/m3_budgets.json) links 93 training slices to "
            "`outputs/<run>/resume_latest.pt`. All 9,750 saved Adam step counters agree within each run. "
            "**Describe the comparison as matched epochs within each dataset.**", "", *rows, "",
            "The logs and `metrics.json` identify seeds 0–2 for all 12 CoT and No-CoT runs. "
            "They used FP16, microbatch 4 and effective batch 256. Both GSM8K seed 0 files lack a "
            "dataset field. Their launch banners and split counts support the assignment.", "",
            "Four slices reached a time limit. The next slices restored earlier epoch boundaries. "
            "The counts exclude discarded work. Eight saved summaries differ from the training output. "
            "Their GSM8K, SVAMP, GSM-Hard and MultiArith answer percentages match later evaluations "
            "1106480, 1109078 and 1109079 at printed precision. "
            "This check does not validate timing, trace metrics or subsequent regrades.", "",
            "[UNVERIFIED] Equal optimizer steps and equal token exposure cannot be claimed. The "
            "[counter check](docs/codi_protocol.md#m3-training-budgets) cannot identify the cause of "
            "each gap, establish historical code identity or confirm scheduler exit status. "
            "No answer or timing result changes status.", ""]


def provenance_ledger():
    data = run.read(provenance.RECORD)
    run.require(data["source"] == provenance.source(), "stale offline provenance check")
    run.require(run.sha_file(provenance.RECORD) == "e6ef64fb21b0249dbe420b8a4cc6315180ada02f97a13877d6353468f3fdfd79",
                "offline provenance needs review")
    return ["### Dataset and selection evidence", "",
            "[VERIFIED — DATA CHECK ONLY] The [offline record](configs/offline_provenance.json) uses "
            "zero-based indices. With case folding and whitespace normalization, neither GSM8K-Aug training "
            "variant shares a question with validation, official test, SVAMP test, MultiArith test or "
            "GSM-Hard. This does not rule out paraphrases or prove historical file identity. "
            "The 385,620 training rows contain 385,533 distinct questions. Rows 44,775 and 198,444 assume "
            "different wheel counts per bus and give answers 62 and 86. Both training variants preserve "
            "answer order. Their questions differ only in whitespace on two rows.", "",
            "**GSM-Hard overlaps GSM8K test.** Of 1,319 questions in each, 329 match and 328 of those "
            "agree on the answer. GSM8K-Aug test row 1309 says 2,280. GSM-Hard row 1318 says 2,180, "
            "which matches the sum of 430, 750, 300 and 700. Exchanging the labels changes zero decisions "
            "on that item in the six saved GSM8K test and 60 GSM-Hard prediction files in the "
            "[prediction register](configs/recorded_predictions.json). Keep both official labels and "
            "denominators. The benchmarks share examples and cannot serve as independent replications.", "",
            "**Logic sources.** The [reproduction](docs/offline_provenance.md) matches all 10,000 "
            "ProntoQA v2 rows in split order, including the proof steps and labels. ProsQA matches all three "
            "Coconut files byte for byte. Its shortcut failure still blocks reasoning claims.", "",
            "[VERIFIED — METADATA ONLY] Each of the 42 M3 training chains prints a single test summary "
            "after the last validation report. The 30 non-adapter runs log 375 epoch validations. "
            "All 255 entries in the 21 available epoch histories agree at printed precision. Eleven runs "
            "have an earlier validation score above the final one. The 12 adapter chains print the final "
            "save before validation and test. This supports fixed-final reporting. Historical source "
            "identity and all selection decisions remain unverified.", "",
            "**Progression used test results.** The [M2 to M3 wrapper](run_m3_12ep_gated.sbatch#L89-L131) "
            "compares Route B with the stronger of fixed CoLaR c=4 and c=5 using GSM8K test summaries. "
            "It prints mean-pooled CoLaR + CA separately. Four early launches stopped at +7.96 points "
            "against an 8.00-point threshold. The 72 training slices used 7.50 points and printed either "
            "+7.96 or +8.21. These are historical launch decisions. Do not describe method selection as "
            "validation-only or the margin as a comparison against CoLaR + CA.", "",
            "### Scoring exclusions", "",
            "[BLOCKED] **GSM8K step scoring.** At test row 319 the [step parser](dlm/eval/gsm8k_metrics.py#L134-L140) "
            "rejects the right side of `<<3/4=3/4>>`. The exact gold trace scores 2/3. The singleton CPU "
            "probe returned the exact gold tokens at factors 1, 2 and 3. This affects one of 4,282 test "
            "steps and zero of 1,573 validation steps. Preserve recorded values. Regrade affected test "
            "traces before citing corrected step scores. Final-answer accuracy uses a separate parser.", "",
            "[BLOCKED] **Historical logic error labels.** In 18 ProntoQA v2 and 18 ProsQA files, "
            "the top-level test error histogram labels every example `malformed_step`, including correct "
            "answers. Exclude these histograms from error analysis. The current junk detector flags no "
            "gold traces on either test split. Logic ValidStep checks syntax and cannot certify entailment. "
            "See [controls and limits](docs/offline_provenance.md#scoring-controls).", ""]


def recovery_ledger():
    data = run.read(recovery.RECORD)
    run.require(data["source"] == recovery.source(), "stale scoring sensitivity")
    run.require(run.sha_file(recovery.RECORD) == "9c747249ff0c93f0f92291b87cfb18b717f257de0e54b9801c2cda722a52520d",
                "review changed score recovery")
    original = run.read(probes.RECORD)["widths"]
    rows = []
    for factor, values in data["fractions"].items():
        diff = 100 * (values["solo"] - original[factor]["solo"])
        rows.append(f"| {factor} | {values['solo']:.3%} | {values['batch']:.3%} | {diff:.5f} |")
    counts = data["incorrect"]
    return ["### Offline scoring sensitivity", "",
            "[VERIFIED — CALCULATION ONLY] **GSM8K reconstruction.** Change only the treatment of "
            "the fractional gold step at test row 319 in the [CPU comparison](#probe-width-comparison). "
            "The saved token hashes identify `3/4` at factors 1, 2 and 3 and `4` at factor 5. "
            "Both decoding widths share the same prefix at this row. The mean over 1,301 nonempty traces "
            "increases equally at both widths, so the width differences remain unchanged. "
            "These are diagnostic lower bounds. They do not replace Table 1, TF or FR scores.", "",
            "| Factor | Singleton | Padded batch | Change at either width (pp) |",
            "| --- | --- | --- | --- |", *rows, "",
            "**Logic answer counts.** Subtracting saved correct counts from each full denominator gives "
            f"{sum(counts['prontoqa'].values())} incorrect answers over 18 × 800 ProntoQA v2 evaluations and "
            f"{sum(counts['prosqa'].values())} over 18 × 500 ProsQA evaluations. The [per-run counts]"
            "(configs/score_recovery.json) cover only the affected files. These totals repeat questions "
            "across models and seeds. They do not identify error types or independently regrade entire splits.", "",
            "**Route B seed 0 spot check.** Job 1156580 printed A100 BF16. The first five ProntoQA v2 "
            "test records in `outputs/audit_rescores_20261225/prontoqa_v2_sample_proofs.json` match the "
            "gold chunks at reconstruction, teacher forcing and free rollout. All five saved answers match "
            "gold. The first separator ends each saved rollout after "
            + ", ".join(map(str, data["proofs"]["latents"])) + " latents respectively. These consecutive "
            "examples cannot establish generalization, causal use of the proof or full-split accuracy. "
            "See the [offline checks](docs/offline_provenance.md#score-recovery).", ""]


def probe_ledger():
    record = run.read(probes.RECORD)
    run.require(record["source"] == probes.source(), "stale probe review")
    reference = run.read(review.PROBE_RECORD)
    lines = ["### Probe width comparison", "",
             "[VERIFIED — CALCULATION ONLY] The [CPU comparison](docs/codi_protocol.md#offline-probe-comparison) "
             "uses one frozen Table 1 decoder per factor, FP16 compression and FP32 decoding. "
             "It scores the same 1,301 nonempty GSM8K test traces in order. Each percentage is mean step "
             "exactness across traces. Improved and worsened count traces whose scores changed when decoded "
             "in padded batches of eight instead of alone. The last batch has five traces.", "",
             "| Factor | Unpadded singleton | Padded batch | Batch minus singleton (pp) | Improved | Worsened | Changed prefix |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    discrepancies = []
    for c in map(str, frozen.FACTORS):
        d = record["widths"][c]
        a, b = d["solo"], d["batch"]
        run.require(d["n"] == 1301 and d["trim_changes"] == 0 and d["trimmed"] == b and
                    0 <= d["improved"] + d["worsened"] <= d["changed_prefix"] <= 1301 and 0 <= a <= 1 and 0 <= b <= 1,
                    f"recheck reconstruction comparison for factor {c}")
        for label, cpu, recorded in (("batch", b, reference["original"][c][0]),
                                     ("singleton", a, reference["replay"][c][0])):
            if abs(cpu-recorded) >= 1e-12:
                discrepancies.append(f"factor {c} {label} {100*(cpu-recorded):+.5f} pp")
        lines.append(f"| {c} | {a:.2%} | {b:.2%} | {(b-a)*100:+.2f} | {d['improved']} | "
                     f"{d['worsened']} | {d['changed_prefix']} |")
    run.require(len(discrepancies) == 1 and discrepancies[0].startswith("factor 3 batch "),
                "review changed reconstruction residuals")
    lines += ["", "Seven of eight reconstruction means agree within 1e-12 when comparing "
              "padded batches with the original and singletons with the V100 replay. "
              f"The only remaining difference (CPU minus recorded) is {discrepancies[0]}. "
              "Trimming decoded tokens to the true length "
              "changed no step scores. The prefix itself can change during decoding. Keep the protocols "
              "separate. Original launch settings, teacher-forced and free-running differences remain "
              "unresolved. See the [paired summaries and file hashes](configs/probe_evidence.json).", "",
              "### EOS probe evidence", "",
              "[VERIFIED — CALCULATION ONLY] All 24 non-CODI EOS summaries in Tables 6–8 for GSM8K and "
              "ProntoQA v2 match the printed score lines at their recorded precision. The "
              "[producer map](configs/probe_evidence.json) links each seed to its scoring log and the "
              "corresponding probe training log. The five schemes have identical reconstruction summaries "
              "within each scheme, including M2 reuse of the GSM8K M3 probes. Zero spread here cannot "
              "establish independent probe stability. Cache identity at launch, historical batch size, "
              "individual generations and the original junk classifications remain unverified.", ""]
    return lines


def panel_ledger():
    record = run.read(saved_panels.RECORD)
    run.require(record["source"] == saved_panels.source(), "stale saved panel review")
    sym, red = record["symbolic"], record["redundancy"]
    run.require(sym["repeated"] == [[108, 119]] and record["arm_order"] == list(saved_panels.grade.ARMS)
                and set(red) == {f"{g}_s{s}" for g in saved_panels.GROUPS for s in range(3)},
                "review panel coverage and repeated questions")
    run.require(sym["jobs"] == ["1160257", "1160258", "1160259", "1160260"]
                and len(sym["families"]) == 7, "review symbolic producers")
    for key, entry in red.items():
        math_task, first = key.startswith("gsm8k_"), key.endswith("_s0")
        cache = ("1145143" if math_task else "1145144") if first else ("1145621" if math_task else "1145622")
        job = "1145187" if first else ("1148980" if math_task else "1150940")
        allowed = {"1145198", "1145280", "1145559"} if first else {job}
        run.require(entry["cache"] == cache and entry["variance"] == job and set(entry["arms"]) <= allowed
                    and len(entry["arms"]) == len(record["arm_order"]) and entry["rows"] == (1319 if math_task else 500)
                    and 1 < entry["six"] <= entry["rows"], f"review cache and producer attribution for {key}")
    rows = sum(v["rows"] for v in red.values())
    six = sum(v["six"] for v in red.values())
    return [
        "### Saved panel verification", "",
        "[POST-PLAN EXTENSION] [VERIFIED — CALCULATION ONLY] The [offline check](scripts/check_saved_panels.py) "
        "links the [per-seed producers](configs/saved_panels.json) to the saved files. "
        "Original code, weight identity, scheduler exit status and current execution remain unverified.", "",
        "**Table 8, GSM-Symbolic.** All 105,000 predictions across seven models and three seeds match the "
        f"question and gold order in `{saved_panels.DATA}`. Zero-based rows 108 and 119 repeat a question "
        "with the same gold. Both count in the 5,000 rows per run (100 templates × 50 instances). "
        f"The current grader parsed {sym['current_parsed']:,} answers versus {sym['previous_parsed']:,} originally. "
        "No correctness decisions changed. Template, instance and training-seed means and both SD conventions "
        "match the saved summaries. This covers the V100 FP16 batch-32 scores only. "
        "It excludes in-distribution comparisons and upstream revision identity.", "",
        f"**Table 8e, redundancy.** The {rows:,} baseline question hashes match normalized test inputs. "
        "Intervention files link by index, gold and baseline prediction and lack independent question hashes. "
        f"Recomputing time, instance and residual variance from {six:,} six-slot trajectories reproduced "
        f"all {3*len(red)} shares across {len(red)} caches. Counts repeat questions across models and seeds. "
        "These baselines are separate from Table 8. ProsQA reasoning claims remain [BLOCKED].", "",
        "**Cache reuse.** Seed 0 caches came from 1145143 and 1145144. The intervention files span "
        "1145198, 1145280 and 1145559. Seeds 1 and 2 reuse caches saved by 1145621 and 1145622 before "
        "smoke failures on GSM8K CODI and ProsQA CoLaR + CA respectively. Logs for 1148980 and 1150940 "
        "show cache skips followed by passing smoke checks for the included models. CODI is excluded.", ""]


def render(jobs, diagnostics, *, document=None):
    """Only validated/live work appears in the replacement table. Finished inputs stay in the register."""
    def tag(task):
        status, job = jobs[task]
        return f"[{status} — {job}]"

    def columns(tasks):
        return " | ".join(tag(t) for t in tasks)

    jobs = dict(jobs)
    probe_job = run.read(review.PROBE_RECORD)["job"]
    for k, jid in frozen.registration().items():
        initial = "COMPLETED" if k == frozen.PROBE and jid == probe_job else "PENDING"
        jobs.setdefault(k, (initial, jid))
    decisions = metrics.approvals(jobs)
    answers = run.read(metrics.ANSWERS)
    approved = reviewed_answers(jobs, answers, disk=False)
    decisions["answers"] = answers | run.read(historical.REVIEWS)["executions"]
    groups = historical.saved(decisions["cpu"], historical.grade.reviewed())
    decisions["saved"] = {key.split("/")[-1] for key in groups}
    claims = (["**Reviewed M3 frozen-weight answer replays.** "
               "Report accuracy on the full split (A100 BF16 bs=1). The seed order is 0, 1, 2. "
               "Parsed counts use finite numeric extraction or a terminal Boolean for logic. "
               "These checks do not certify training provenance or comparative efficiency.", "",
               "| Split | Model | Mean ± training-seed SD | Correct | Parsed | Jobs and raw predictions |",
               "| --- | --- | --- | --- | --- | --- |", *approved, ""] if approved else
              ["**No M3 answer has completed the three-seed bs=1 execution review.**", ""])
    lines = [
        "# Results Log", "",
        "## Claim Ledger", "",
        "**Queue snapshot.** The December 29 offline reviews left the December 28 job snapshot unchanged. "
        "See [probe checks](#probe-width-comparison), [M3 headers](#m3-checkpoint-headers) "
        "and [training budgets](#m3-training-budgets). "
        "Refresh the scheduler register before relying on job states.", "",
        *claims, *metrics.ledger(decisions),
        "The [review register](configs/reviewed_metrics.json) separates CPU checks, pilot results and "
        "three-seed cohorts. [REVIEW DUE] means all producers finished and a decision is outstanding. "
        "A reviewed replacement applies only to the named measure in the ledger. Historical cells retain "
        "their original values.", "",
        "**How to read the status column.** Only [VERIFIED — CURRENT] cells in the claim ledger can be "
        "cited as current. [VERIFIED — CALCULATION ONLY] covers arithmetic on the named inputs. An artifact tag "
        "describes the source. A PASS in a gate column describes that gate alone.", "",
        "- **Replacement queued** and **verification in progress** identify pending and running jobs "
        "for the named measures. Follow the job IDs in the register for split and seed coverage.",
        "- **Unverified — unscheduled** means no active replacement or review job for that scope. "
        "Rescoring and independent reruns can support a calculation while the original implementation remains unverified.",
        "- **Blocked** means that a failed gate, shortcut or unresolved disagreement prevents reuse. "
        "No job can promote its own result by finishing.", "",
        "Start with the [recorded measurements](#recorded-measurements) for the original experiments. "
        "Use the [per-seed replacement register](#active-replacements) for the current implementation. "
        "Check the [queue](#current-queue-snapshot-2026-12-28) for dependencies.", "",
        "| Scope | Evidence and interpretation | Current status |",
        "| --- | --- | --- |",
        "| Tables 1–4 | Probe recovery, depth controls, data audit and C1 measurements | "
        "[PARTIAL] [Table 1 mismatch](#unified-probe-replay). Original evaluator revisions unverified. See the [CPU replication](#frozen-bbh-replay) and [frozen evaluations](#earlier-frozen-weight-replays). |",
        "| Tables 5–6 | M1 recovery and generator accuracy measure different stages. "
        "M2 compares generators at similar latent counts. | [PARTIAL] Historical pilots. "
        "The recorded failed reconstruction gates remain blocked. |",
        "| Tables 7–8 | ProntoQA v2 and GSM8K frozen-weight answers and timing | "
        "[Replacement jobs by measure](#active-replacements). Historical probes remain separate. |",
        "| ProsQA | Prompt-only shortcuts exceeded the audit threshold | BLOCKED for reasoning claims. |",
        "| CODI | [HOLD] [Preflight review](docs/codi_protocol.md#preflight-decision) found training recipe differences in v2 | "
        "[GSM8K v2 jobs](#active-replacements). No pooled v1 or legacy comparison. |",
        "| Tables 8a–8f | Exploratory diagnostic subsets | [POST-PLAN EXTENSION] "
        "Other slices remain [archived](results_log_archive.md#pre-certification-snapshot-1624a13) and unverified. |", "",
        *offline_ledger(),
        *metadata_ledger(),
        *budget_ledger(),
        *provenance_ledger(),
        *recovery_ledger(),
        *probe_ledger(),
        *panel_ledger(),
        *historical.controls(decisions["cpu"]), *historical.ledger(groups),
        *review.probe_table(jobs),
        review.annotate("\n".join(synthetic.render()), jobs, decisions),
        "**Diagnostic checks.** Table 8d counts changes in correctness, including repeated interventions "
        "on one problem. A wrong answer changing to another wrong answer contributes zero flips. "
        "The verifier pairs the cached baseline and extracted counterfactual answer at each slot. "
        "For Table 8f it recounts local uptake over eligible edits and outcome labels over edits "
        "with unique targets. It cannot independently establish the semantic validity of those labels.", "",
        review.annotate(evidence.snapshot(review.raw_document(document)), jobs, decisions).rstrip(), "",
        "## Active replacements", "",
        "Each cell names its producing job. COMPLETED alone records execution. See the ledger for decisions. Check the [queue](#current-queue-snapshot-2026-12-28) "
        "for prerequisites. Hold three-seed comparisons until all inputs pass the evidence review. "
        "The answer replay evaluates frozen weights and cannot establish which training code created them.", "",
        "| Dataset and measure | Method | Seed 0 | Seed 1 | Seed 2 |",
        "| --- | --- | --- | --- | --- |",
    ]

    def cell(scope, label, tasks):
        # A finished component is provenance, never a surrogate for an approved numeric cell.
        if any(t not in jobs for t in tasks):
            return  # Partial registration is permitted only during preflight.
        lines.append(f"| {scope} | {label} | {columns(tasks)} |")

    for ds, scope in (("gsm8k", "GSM8K-Aug test"), ("prontoqa", "ProntoQA v2 test")):
        for family in panel.families(ds + "-0"):
            tasks = [f"{ds}-{seed}" for seed in range(3)]
            id_tasks = tasks.copy()
            if ds == "gsm8k" and family in panel.REPLAY:
                id_tasks[0] = "replay"
            cell(scope + " answer", METHODS[family], id_tasks)
            if ds == "gsm8k":
                cell("OOD math answer", METHODS[family], tasks)
            cell(scope + " latency and KV", METHODS[family], [f"timing-{ds}"] * 3)
    cell("GSM8K-Aug test, OOD math, latency and KV", "CODI v2", [f"epoch10-{i}" for i in range(3)])
    cell("GSM8K-Aug EOS probe", "CODI v2", [f"probe-{i}" for i in range(3)])
    if frozen.registration():
        lines.extend(["", "### Earlier frozen-weight replays", "",
                      "Each row checks saved weights at bs=1. New outputs go under `outputs/review_frozen_<task>/`. "
                      "The V100 FP16 backbone uses the four existing FP32 unified probes on nonempty traces. "
                      "The A100 BF16 panels use validation, test and all three math OOD splits. "
                      "Codec panels recompute validation and test ceilings plus test TF and FR. "
                      "These jobs cannot repair a historical training defect.", "",
                      "| Task | Frozen models | Status |", "| --- | --- | --- |"])
        for task in frozen.TASKS:
            label = ", ".join(f"`{g}_s{task[-1]}`" for g in frozen.groups(task)) or "Unified probe (c=1, 2, 3, 5)"
            lines.append(f"| {task} | {label} | {tag(task)} |")
    lines += [
        "", "### Measurement scope", "",
        "- Full test answer accuracy counts correct answers over all examples, including parse failures. "
        "GSM8K-Aug has 1,319 examples and ProntoQA v2 has 800. OOD math covers SVAMP (300), "
        "GSM-Hard (1,319) and MultiArith (180, duplicates retained). Use the current numeric Decimal "
        "grader and normalized text matching for logic. Preserve raw predictions and report parse counts.",
        "- M3 frozen non-CODI models use greedy A100 BF16 bs=1. The paired replay also runs bs=32 on "
        "the three seed-zero cells assigned to it. Each non-CODI timing job covers its listed methods "
        "and seeds on one full A100 BF16 using the same 200-example prefix, synchronized bs=1.",
        "- CODI uses fixed final weights after ten epochs, A100 BF16, microbatch 8, effective batch 128, "
        "evaluation batch 32 and a separate bs=1 timing pass. The EOS probe uses a 40 GB A100 slice, "
        "20,000 updates and batch 16. Review StepFull, ProbAll and Valid on the full test denominator.",
        "- For every promoted mean report all three training seeds and sample SD (ddof=1). "
        "Keep ceiling, TF, free-running, error types, latent count, KV and both timing modes with the "
        "comparison. None can be inferred from answer accuracy.", "",
        "## Current Queue Snapshot (2026-12-28)", "",
        "Statuses reflect Slurm accounting by job ID. Live queue membership and dependencies require "
        "a separate scheduler check. The controller was unreachable during the saved-answer review.", "",
        "Implementation SHA-256 `" + run.fingerprint() + "`",
        "","Panel SHA-256 `" + panel.fingerprint() + "`",
        "","Frozen evaluation SHA-256 `" + frozen.fingerprint() + "`",
        "","Probe comparison SHA-256 `" + run.sha_file(review.PROBE_RECORD) + "`",
        "","BBH replay SHA-256 `" + run.sha_file(synthetic.REPORT) + "`",
        "","BBH input manifest SHA-256 `" + run.sha_file(synthetic.PINS) + "`",
        "","Review decisions SHA-256 `" + run.sha_file(metrics.REVIEWS) + "`",
        "","Offline review SHA-256 `" + run.sha_file(Path("configs/offline_review.json")) + "`",
        "", "Saved panel review SHA-256 `" + run.sha_file(saved_panels.RECORD) + "`",
        "", "M3 metadata review SHA-256 `" + run.sha_file(metadata.RECORD) + "`",
        "", "M3 budget review SHA-256 `" + run.sha_file(budgets.RECORD) + "`",
        "", "Offline provenance SHA-256 `" + run.sha_file(provenance.RECORD) + "`",
        "", "Score recovery SHA-256 `" + run.sha_file(recovery.RECORD) + "`",
        "", "Probe evidence SHA-256 `" + run.sha_file(probes.RECORD) + "`",
        "","Historical evidence SHA-256 `" + run.sha_file(historical.REVIEWS) + "`",
        "","Answer decisions SHA-256 `" + run.sha_file(metrics.ANSWERS) + "`",
        "","Prediction review SHA-256 `" + run.sha_file(frozen.grade.RECORDS) + "`",
        "","Metric sources SHA-256 `" + run.sha_file(Path("configs/metric_sources.sha256")) + "`", "",
        "CODI v2 OOD metrics are summaries. The registered evaluator saves raw answers for GSM8K test only. "
        "Keep OOD answer claims unverified until a separate prediction export permits independent grading. "
        "The paired Route B seed-zero evaluation does not include TF or ceiling. Its three-seed trace "
        "comparison therefore stays unverified.", "",
        "The ten epoch allocations for each seed form a single training run. Each subsequent epoch "
        "and probe requires the prior job to finish successfully. The [protocol](docs/codi_protocol.md) "
        "lists output paths, gates and review steps.", "",
    ]
    for group, tasks in (("current", CURRENT), ("panel", panel.TASKS), ("frozen", frozen.TASKS)):
        for task in tasks:
            if task in jobs:
                lines.append(f"- {tag(task)} `{group}/{task}`")
    lines += ["", "## Outstanding work outside active comparisons", "",
              "### Diagnostics only", ""]
    for jid, label in DIAGNOSTICS.items():
        state = diagnostics[jid]
        run.require(state in ("RUNNING", "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY"),
                    "unknown diagnostic state")
        lines.append(f"- [HISTORICAL — {jid}] [{state} — {jid}] ProntoQA CODI {label} "
                     "([POST-PLAN EXTENSION], unpinned launch).")
    lines += [
        "", "### Exclusions and prerequisites", "",
        "- Tables 1–4. The original unified probes, synthetic controls, data audits and C1 checks "
        "remain historical. The ledger identifies the separate CPU checks. Reconcile splits, training seeds, evaluator source and original launch evidence "
        "before reuse. Additional synthetic experiments are paused.",
        "- Tables 5–6. M1 and M2 gate history, the optional causal variant and pilot comparisons lack "
        "current execution receipts. Preserve failed gates and single-seed caveats. No generator follows "
        "a failed reconstruction gate. No three-epoch CODI replacement is scheduled.",
        "- Tables 7–8. ProntoQA CODI stays outside the summary pending collapse diagnosis. ProsQA (500) "
        "failed its shortcut audit. Neither has corrected CODI training queued. Historical probe, "
        "timing, error and efficiency cells outside the scopes listed above still need independent evidence.",
        "- Tables 8a–8f and legacy CODI. The complete exploratory studies and superseded recipes remain archived. "
        "Missing historical log pairs cannot establish execution provenance. Do not merge v1 and v2 seeds.",
        "- Treat figures, previously distributed reports, drafts and public summaries as historical until "
        "regenerated from approved cells. External checkpoints and anonymous packaging await release review.",
        "", "## Recent Changelog", "",
        "- 2026-12-29. Added [fraction sensitivity and logic answer checks](#offline-scoring-sensitivity). "
        "The original score exclusions and historical queue snapshot remain in effect.",
        "- 2026-12-29. Checked [splits and selection](#dataset-and-selection-evidence) and marked "
        "[scoring exclusions](#scoring-exclusions). No score substitutions or job status changes.",
        "- 2026-12-29. Reconciled [M3 training budgets](#m3-training-budgets) and traced revised "
        "answer summaries to their evaluation logs. The December 28 queue snapshot remains historical.",
        "- 2026-12-29. Inspected [M3 headers](#m3-checkpoint-headers), replayed "
        "[reconstruction at both widths](#probe-width-comparison) and reconciled EOS score logs offline.",
        "- 2026-12-29. Checked [GSM-Symbolic and Table 8e](#saved-panel-verification) offline. "
        "Queue labels retain the December 28 snapshot. No execution promotions.",
        "- 2026-12-28. Added [offline file and padding checks](#offline-evidence-review). No scheduler refresh or execution promotions.",
        "- 2026-12-28. Separated verified saved-answer calculations and BBH control differences from execution claims.",
        "- 2026-12-28. Added metric-specific review decisions and separated CPU recounts from training claims.",
        "- 2026-12-28. Updated the [unified probe replay](#unified-probe-replay) and added "
        "metric-specific review status to the recorded tables. Kept both sets of probe measurements.",
        "- 2026-12-28. Added a separate frozen synthetic evaluation and checked single-slot "
        "transitions and semantic label denominators. Registered inference-only replays of earlier panels.",
        "- 2026-12-28. Regraded historical predictions and checked paired fallback decisions. "
        "The original GSM-Hard and multi-slot rows remain in the archive at revision `fcd77a0`.",
        "- 2026-12-28. Restored disk-derived Tables 1–8 and selected 8a–8f diagnostics. "
        "Separated artifact checks, current replay reviews and unscheduled gaps. "
        "Preserved the complete earlier log and its original claim ledger in the archive.",
        "- 2026-12-28. Archived the previous log verbatim at revision `1624a13`. ProsQA v1 job "
        "1153446 COMPLETED with exit 0:0 at the epoch budget boundary. Its continuations remain cancelled. "
        "The allocation did not produce a fixed-final result. See `logs/psq_codif_s0a_1153446.out`.",
        "- The unstarted timing job 1163022 was cancelled. The replacement timing panels use the "
        "trainer’s explicit fallback for a null CoLaR generation limit. See the protocol for the original failure.",
        "", "## External Recipe & Split Disclosures", "",
        "See the [contract](docs/spec_contract.md) and [CODI comparison](docs/codi_protocol.md). "
        "The controlled setup uses Llama-3.2-1B-Instruct with seven LoRA targets. CoLaR uses "
        "fixed compression and greedy decoding. These runs do not establish numerical parity with "
        "published tables. Full historical disclosures accompany the archived tables.", "",
        "The December 3 directive specifies seven LoRA targets and a matched CODI training budget. "
        "Both agree with the upstream GSM8K launcher. December 6 adds the CODI probe and retains CoLaR + CA.", "",
        "**CODI v2 hold.** The [preflight review](docs/codi_protocol.md#preflight-decision) compares "
        "the reference and registered code. Microbatch normalization, AdamW decay groups and warmup "
        "differ without a plan directive. Keep the padding fix. Disclose the project splits, seeds, "
        "prompt spacing, grading and partial-window weighting separately. The snapshot records prior "
        "submissions. This review changes no jobs and certifies no scores.", "",
        "The [Track A reconstruction diagnostic](docs/codi_protocol.md#offline-probe-comparison) uses "
        "CoLaR's square-root pooling rule and a project-specific trace layout. Upstream CoLaR "
        "(`4d8aced1b0e17db0c52ea14dacf4f77c0543fdc4`) includes a separator and additional alignment padding. "
        "The diagnostic supplies a lower bound. Neither decoding width has been designated as the "
        "historical launch setting.", "",
    ]
    return "\n".join(lines)


def check_document(text, preparing=False):
    jobs = read_register(text, preparing)
    statuses = {j: s for j, s in re.findall(r"\[HISTORICAL — (\d+)\] \[([A-Z_]+) — \1\]", text)}
    expected = render(jobs, statuses, document=text)
    if text != expected:
        import itertools
        i = next((i for i, (x, y) in enumerate(itertools.zip_longest(
            text.splitlines(True), expected.splitlines(True)), 1) if x != y), 0)
        raise ValueError(f"unbound claim, status or replacement mapping at L{i}")
    return jobs, statuses


if __name__ == "__main__":
    # Print a candidate only. Do not mutate the log, git or Slurm.
    from scripts.verify_results_log import query_sacct_states
    jobs = read_register(Path("results_log.md").read_text())
    states = query_sacct_states([j for _, j in jobs.values()] + list(DIAGNOSTICS))
    refreshed = {task: (states[j], j) for task, (_, j) in jobs.items()}
    run.require(all(s in {"COMPLETED", "PENDING", "RUNNING"} for s, _ in refreshed.values()),
                "failed or missing replacements need triage")
    print(render(refreshed, states), end="")
