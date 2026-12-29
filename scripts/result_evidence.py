"""Rebuild the historical measurement section from saved artifacts, without model inference.

The source-only checkout carries the reviewed section in results_log.md. The disk
gate regenerates it independently, including all aggregates and gate decisions.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from scripts import regrade_records as grade

START = "## Recorded measurements"
END = "## Active replacements"
DIGEST = "27d4363bc854b0d9b702f0d1348b97eb20d116280eb5740fcba6d99b95714163"
SEEDS = ("s0", "s1", "s2")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def section(text):
    require(text.count(START) == text.count(END) == 1, "missing or duplicate measurement section")
    return START + text.split(START, 1)[1].split(END, 1)[0]


def snapshot(text=None):
    block = section(Path("results_log.md").read_text() if text is None else text)
    require(hashlib.sha256(block.encode()).hexdigest() == DIGEST, "measurement snapshot changed")
    return block


def check_disk(text, root=Path(".")):
    sources = set()
    rendered = rebuild(root, sources)
    require(section(text) == rendered, "saved measurements disagree with raw artifacts")
    pinned = {line.split("  ", 1)[1] for line in (root / "configs/metric_sources.sha256").read_text().splitlines()}
    require(sources <= pinned, f"untracked measurement inputs {sorted(sources - pinned)}")
    return len(sources)


def rate(x):
    require(type(x) in (float, int) and 0 <= x <= 1, f"invalid rate {x}")
    return x


def answer(record, n, key="answer_accuracy"):
    require(record["n"] == n == record.get("n_evaluated", n), f"incomplete split, expected {n}")
    x = rate(record[key])
    require(abs(x*n - round(x*n)) < 1e-6, f"fractional answer count {x} of {n}")
    return x


def codec_values(data, dev=500, test=1319):
    v, t = data["dev_ceiling"], data["test_ceiling"]
    step = rate(v["step_exact_accuracy"])
    require(data["gate_threshold"] == .95 and data["gate_passed"] is (step >= .95),
            "missing or inconsistent dev reconstruction gate")
    return [answer(v, dev), answer(t, test), step, rate(t["step_exact_accuracy"])]


def summary(xs, *, percent=True, population=False, seeds=False):
    require(len(xs) in (1, 3), "incomplete training seeds")
    values = [100 * rate(x) if percent else x for x in xs]
    require(all(math.isfinite(x) and x >= 0 for x in values), "invalid metric")
    result = f"{statistics.mean(values):.2f}"
    if len(values) == 3:
        sd = statistics.pstdev if population else statistics.stdev
        result += f" ± {sd(values):.2f}"
    if percent:
        result += "%"
    if seeds and len(values) > 1:
        result += " (" + ", ".join(f"{x:.2f}" for x in values) + ")"
    return result


class Evidence:
    def __init__(self, root, sources):
        self.root, self.sources, self.lines = root, sources, []

    def read(self, name):
        path = "outputs/" + name
        self.sources.add(path)
        return (self.root / path).read_text()

    def data(self, name):
        return json.loads(self.read(name + ".json"))

    def table(self, headers, rows):
        self.lines.extend(["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)])
        for row in rows:
            require(len(row) == len(headers), "unbalanced table")
            self.lines.append("| " + " | ".join(map(str, row)) + " |")
        self.lines.append("")

    def heading(self, number, name, source, limit):
        self.lines.extend([f"### {number}. {name}", "", "**Measurement** · " + source, "", "**Limits** · " + limit, ""])


def track_a(e):
    e.heading(1, "Unified CoLaR probe", "Job 1106523 [ARTIFACT] · V100 · one probe seed. "
              "The file `outputs/track_a_unified_probe/unified_probe_metrics.json` covers 1,301 nonempty traces "
              "out of 1,319. The execution dtype and batch remain unverified.",
              "Step exactness with gold, teacher-forced (TF) and free-running (FR) latents bounds what this "
              "decoder recovered. It cannot establish what the model used to answer.")
    probe = e.data("track_a_unified_probe/unified_probe_metrics")
    rows = []
    for c in (1, 2, 3, 5):
        p = probe[f"c={c}"]
        parts = [p[k] for k in ("reconstruction_ceiling_lower_bound", "teacher_forced", "free_running")]
        require(p["compression_factor"] == c and all(x["n"] == 1301 for x in parts), "probe coverage")
        ceiling, tf, fr = [rate(x["step_exact_accuracy"]) for x in parts]
        rows.append([f"{c} [ARTIFACT]", f"{ceiling:.2%}", f"{tf:.2%}", f"{fr:.2%}",
                     f"{fr/ceiling:.3f}", f"{100*(1-ceiling):.2f} / {100*(ceiling-fr):.2f}"])
    e.table(["Compression", "Reconstruction", "TF", "FR", "FR / reconstruction", "Losses in pp, 1−recon / recon−FR"], rows)

    e.heading(2, "BBH R32K8 mechanism controls", "The saved text reports depth accuracy for 2,048 examples × "
              "three eval seeds. Values below use the displayed training-seed percentages (s0, s1, s2), "
              "population SD, ddof=0. Rounding can change the last digit. V100 control jobs 1087067 and "
              "1081898 [ARTIFACT]. Original baseline allocation, precision and batch remain unverified.",
              "These synthetic controls test depth sensitivity. They cannot establish transfer to an LLM. "
              "The current plan pauses additional synthetic diagnostics.")
    rows = []
    for label, paths in [
        ("AR", ["bbh_r32_multiseed.txt", "bbh_r32_k8_s1_eval.txt", "bbh_r32_k8_s2_eval.txt"]),
        ("Larger head", [f"ta_ar_bighead_bbh_r32_25k_{s}.txt" for s in SEEDS]),
        ("Two passes", [f"ta_ar_2pass_bbh_r32_25k_{s}.txt" for s in SEEDS]),
    ]:
        scores = [dict(re.findall(r"Depth (\d+):\s+([\d.]+)%", e.read(p))) for p in paths]
        rows.append([label + " [ARTIFACT]", *[summary([float(x[d])/100 for x in scores],
                                                     population=True, seeds=d=="8") for d in "1248"]])
    files = [e.read(f"c3a_bbh_r32_25k_{s}.txt") for s in SEEDS]
    for t in (1, 4, 16):
        matches = [re.findall(rf"T=\s*{t} \| D=4:\s+([\d.]+)% \| D=8:\s+([\d.]+)%", x) for x in files]
        require(all(len(m) == 1 for m in matches), "C3a missing/duplicate seed result")
        rows.append([f"C3a T={t} [ARTIFACT]", "—", "—", *[
            summary([float(m[0][i])/100 for m in matches], population=True, seeds=True) for i in (0, 1)]])
    e.table(["System", "Depth 1", "Depth 2", "Depth 4", "Depth 8"], rows)

    e.heading(3, "Data and LoRA audit", "CPU snapshot in `outputs/track_a_data_audit.json`. "
              "The original launch is unverified. Step totals here use the nonempty-step convention.",
              "The file describes counted steps and configured targets. Matching token counts cannot "
              "establish identical token sequences or runtime module selection.")
    a = e.data("track_a_data_audit")
    require(a == e.data("verification_20261228_1919/track_a/outputs/track_a_data_audit"), "data audit drift")
    e.lines.extend(["A fresh offline CPU recount matched the complete JSON in "
                    "`outputs/verification_20261228_1919/track_a/outputs/track_a_data_audit.json`. "
                    "Its LoRA section is a configuration list, independent of weight inspection.", ""])
    e.table(["Split", "Examples", "Steps", "Steps per example"], [
        [k + " [ARTIFACT]", f"{v['n_examples']:,}", f"{v['total_steps']:,}", f"{v['mean_steps_per_trace']:.2f}"]
        for k, v in a["step_count_audit"].items() if isinstance(v, dict) and "n_examples" in v])
    e.table(["Test chunking", "CoLaR chunks", "C1 chunks", "Mean tokens, CoLaR / C1", "Exact token match"], [
        [k + " [ARTIFACT]", f"{v['mean_L_colar_newline']:.2f}", f"{v['mean_L_c1_merge']:.2f}",
         f"{v['mean_toks_colar_newline']:.2f} / {v['mean_toks_c1']:.2f}", f"{v['exact_tok_match_c1_vs_nl']:.2%}"]
        for k, v in a["c1_chunk_and_content_audit"].items() if isinstance(v, dict) and "mean_L_c1_merge" in v])
    e.table(["Phase", "Targets", "Rank / alpha"], [
        [k + " [ARTIFACT]", ", ".join(v["target_modules"]), f"{v['lora_r']} / {v['lora_alpha']}"]
        for k, v in a["lora_targets_audit"].items()])


CODECS = (
    "local_codec_r1", "causal_q_codec_r1", "local_codec_r5", "m2_res_colar_r5_lam0.02",
    "m2_res_colar_r5_lam0.1", "m2_res_colar_r5_lam0.5", "m2_compute_aware_b12_4",
    "surprisal_step_aligned_codec", "surprisal_unaligned_codec", "surprisal_nl_step_aligned_codec",
    "tail_surp_s1_aug", "tail_surp_s1_nl", "peak_dual_s1_aug", "peak_dual_s1_nl", "nl_clause_pd_s1",
    "ca_codec_b8_8", "ca_codec_b8_3", "ca_codec_b16_5",
)
C1 = ("ta_idtok_colar_c2", "full_p2a_colar_c1_c2_cp2", "ta_idtok_colar_c3", "full_p2a_colar_c1_c3_cp3")
M1 = {"local_colar_gen_r1": 0, "causal_q_colar_gen_r1": 1}
M2 = {"m2_colar_7mod_c5": None, "m2_colar_7mod_c4": None, "m2_colar_ca_b12_4": None,
      "m2_local_colar_gen_r5": 2, "m2_res_colar_gen_r5_lam0.02": 3, "m2_res_colar_gen_r5_lam0.1": 4,
      "m2_res_colar_gen_r5_lam0.5": 5, "m2_compute_aware_gen_b12_4": 6}
EXTRA = {"colar_surp_aug_step": None, "colar_tail_surp_aug": None, "surprisal_step_aligned_gen": 7,
         "surprisal_unaligned_gen": 8, "tail_surp_s2_aug": 10, "peak_dual_s2_aug": 12,
         "ca_gen_b8_8": 15, "ca_gen_b8_3": 16, "ca_gen_b16_5": 17}


def codec_table(e):
    e.heading(5, "M1 and M2 codec gates", "Each row uses `codec_metrics.json` under its output directory. "
              "Dev n=500, test n=1,319. Gate on dev step exactness ≥95%. "
              "The local R=1 log (1087062 [ARTIFACT], A100 BF16, training batch 256) agrees with the JSON. "
              "The optional causal_q codec ran under 1090178 [ARTIFACT].",
              "Answer recovery uses reconstructed gold traces. Separate step scores decide whether generator "
              "training is allowed. A failed gate blocks progression even when answer recovery is high. "
              "No PAD-sliced replacement is assumed.")
    rows = []
    for i, prefix in enumerate(CODECS):
        for seed in SEEDS if i == 6 else SEEDS[:1]:
            name = prefix + "_" + seed
            d = e.data(name + "/codec_metrics")
            values = codec_values(d)
            label = " [POST-PLAN EXTENSION]" if i >= 7 else ""
            rows.append([f"`{name}` [ARTIFACT]{label}", *[f"{v:.2%}" for v in values],
                         "PASS" if d["gate_passed"] is True else "**FAIL · BLOCKED**"])
    e.table(["Codec", "Dev answer", "Test answer", "Dev step", "Test step", "Recorded gate"], rows)
    txt = e.read("phase1b_gen_r1_s0.txt")
    tf = re.search(r"Teacher-Forced Step Acc\s+: ([\d.]+%)", txt)[1]
    acc, fr = re.search(r"Free-Running Accuracy\s+: ([\d.]+%) \| Step Exact = ([\d.]+%)", txt).groups()
    flow = [["Phase 1b [PARTIAL]", acc, "—", tf, fr, "—"]]
    ceiling = codec_values(e.data("local_codec_r1_s0/codec_metrics"))[3]
    for budget in ("1x", "3x"):
        d = e.data(f"local_flow_gen_r1_s0/metrics_{budget}")
        trace = d["free_running"]
        flow.append([f"Local Flow-AR {budget} [ARTIFACT]", f"{answer(trace, 1319):.2%}", f"{ceiling:.2%}",
                     f"{d['teacher_forced']['step_exact_accuracy']:.2%}", f"{trace['step_exact_accuracy']:.2%}",
                     f"{d['mean_latent_steps']:.2f}"])
    e.lines.extend(["**Flow pilots** · One seed. Phase 1b survives as `outputs/phase1b_gen_r1_s0.txt` only. "
                    "The local pilot trained in 1087304 [ARTIFACT]. The displayed re-evaluation is from "
                    "1109114 [ARTIFACT]. Its 3x result differs from the training log.", ""])
    e.table(["Generator", "Test answer", "Test ceiling", "TF", "FR", "Latent steps"], flow)


VALIDATION_JOBS = {
    "local_colar_gen_r1": ("1087063",), "causal_q_colar_gen_r1": ("1090179",),
    "m2_compute_aware_gen_b12_4": ("1095049", "1095876", "1095877"),
    "m2_local_colar_gen_r5": ("1095013",), "m2_res_colar_gen_r5_lam0.02": ("1095050",),
    "m2_res_colar_gen_r5_lam0.1": ("1095040",), "m2_res_colar_gen_r5_lam0.5": ("1095048",),
    "surprisal_step_aligned_gen": ("1120747",), "surprisal_unaligned_gen": ("1120748",),
    "tail_surp_s2_aug": ("1122500",), "peak_dual_s2_aug": ("1122643",),
    "ca_gen_b8_8": ("1122843_0",), "ca_gen_b8_3": ("1122843_1",), "ca_gen_b16_5": ("1122843_2",),
}


def verify_resume(root):
    # A later successful job reused the failed job's files. Keep the distinction testable.
    first = (root / "logs/residual_rescores_mig_1154743.out").read_text()
    err = (root / "logs/residual_rescores_mig_1154743.err").read_text()
    resume = (root / "logs/rescore_p34_1156580.out").read_text()
    require("KeyError: 'valid_step_rate'" in err and "dump_prontoqa_v2_proofs" in err,
            "unexpected cause of partial rescore")
    saves = re.findall(r"^\[(nocot-id|gsm_hard) (m3_\w+)\]", first, re.M)
    for tag, phase, count in (("nocot-id", 1, 3), ("gsm_hard", 2, 18)):
        original = {name for key, name in saves if key == tag}
        reused = re.findall(rf"^\[resume-skip Phase {phase}\] (m3_\w+) ", resume, re.M)
        require(len(reused) == count and set(reused) <= original, "inconsistent partial rescore lineage")


class Measurements:
    """One record per run. Keep rescored splits separate from the original grader."""

    def __init__(self, e):
        self.e = e
        self.records = {(r["run"], r["split"]): r for r in grade.reviewed().values() if "strict" in r}
        hard = e.data("audit_rescores_20261225/gsm_hard_summary")["runs"]
        self.hard = {x["name"]: x["metrics"] for x in hard if x["status"] == "ok"}
        require(len(hard) == len(self.hard), "duplicate or failed decimal rescore")
        self.cot = e.data("cot_rescore_fixed_regex/summary")["runs"]
        self.direct = {r["run_name"]: r for r in e.data("audit_rescores_20261225/nocot_id_summary")["runs"]}
        self.ood = e.data("audit_rescores_v100_20261227/nocot_svamp_multiarith_summary")["runs"]
        self.symbolic = e.data("gsm_symbolic_eval/gsm_symbolic_merged_m3_sched")["runs"]
        self.timing = {ds: e.data(f"m3_{ds}_bs1_a100_matched")["per_seed"] for ds in ("gsm8k", "prosqa")}

    def record(self, group, seed, ds, codec=None):
        name = f"{group}_{seed}"
        n = {"gsm8k": 1319, "prosqa": 500, "prontoqa": 800}[ds]
        full = group.startswith("m3_")
        e = self.e
        if group == "m3_cot_10ep":
            metrics = self.cot[name]["test"]
            ood = self.cot[name]["ood"]
        elif group == "m3_nocot_10ep":
            metrics = self.direct[name]["test"]["metrics"]
            ood = {k: v["metrics"] for k, v in self.ood[name]["splits"].items()}
        elif ds != "gsm8k" and ("_cot_" in group or "_nocot_" in group):
            metrics = e.data(name + "/metrics")["test"]
        else:
            metrics = e.data(name + "/metrics_" + ds)
            if ds == "gsm8k":
                ood = e.data(name + "/metrics_ood")
        row = {"test": answer(metrics, n), "L": metrics.get("mean_n_latent_forward")}
        if ds == "gsm8k":
            h = self.hard[name]
            row.update(svamp=answer(ood["svamp"], 300), hard=answer(h, 1319, "exact_decimal_accuracy"),
                       parsed=h["exact_decimal_parsed"], ma=answer(ood["multiarith"], 180))
            rescore = self.records[name, "gsm_hard"]
            require(rescore["saved"]/1319 == row["hard"] and rescore["old_parsed"] == row["parsed"],
                    "wrong GSM-Hard source")
            row.update(hard=rescore["correct"]/1319, parsed=rescore["parsed"])
            for key, split in (("test", "test"), ("svamp", "svamp"), ("ma", "multiarith")):
                if (name, split) in self.records:
                    r = self.records[name, split]
                    require(r["correct"]/r["n"] == row[key], "regraded ID or OOD disagreement")
            if full:
                sym = self.symbolic[name]
                row["symbolic"] = answer(sym, 5000, "acc")
                require(sym["correct"] == round(row["symbolic"] * 5000) == self.records[name, "symbolic"]["correct"], "wrong symbolic count")
        if codec:
            dev = {"gsm8k": 500, "prontoqa": 200, "prosqa": 300}[ds]
            gate = e.data(f"{codec}_{seed}/codec_metrics")
            row["ceiling"] = codec_values(gate, dev, n)[3]
            require(gate["gate_passed"] is True, f"failed prerequisite for {name}")
            tf, fr, dec = (metrics[k] for k in ("teacher_forced_trace", "codec_decoded_trace", "decodability"))
        elif group.startswith("m2_colar_") or (full and "_colar" in group):
            suffix = {"gsm8k": "s20000", "prontoqa": "s8000", "prosqa": "fixed"}[ds]
            probe = e.data(f"{name}/probe_decomposition_eos_{suffix}")
            require(probe["eos_stop"] is True and probe["reconstruction_ceiling"]["n"] == n, "wrong probe")
            row["ceiling"] = probe["reconstruction_ceiling"]["step_exact_accuracy"]
            tf, fr, dec = (probe[k] for k in ("teacher_forced", "free_running", "free_running_decodability"))
        else:
            dec = None
        if dec is not None:
            require(tf["n"] == fr["n"] == dec["n_problems"] == n, "wrong trace denominator")
            row.update(tf=tf["step_exact_accuracy"], fr=fr["step_exact_accuracy"],
                       full=dec["full_step_decodability"], all=dec["problem_full_step_decodability"],
                       valid=dec["valid_step_rate"], gold=dec["n_gold_steps"], pred=dec["n_pred_steps"])
        if full and ds in self.timing:
            timing = self.timing[ds][group][seed]
            require(timing["n_samples"] == 200, "incomplete timing")
            row.update(ms=timing["ms_per_sample"], kv=timing["mean_kv_kb"])
        if (group in M2 and codec is None) or group in ("colar_surp_aug_step", "colar_tail_surp_aug"):
            history = e.data(name + "/epoch_history")
            require(history[-1]["epoch"] == 3, "wrong validation epoch")
            row["dev"] = history[-1]["val_answer_accuracy"]
        if group in (M2.keys() | EXTRA.keys()) and group not in {
                "m2_res_colar_gen_r5_lam0.02", "m2_res_colar_gen_r5_lam0.5"}:
            filename = "efficiency_gsm8k" if group == "m2_colar_7mod_c5" else "efficiency_bs1"
            timing = e.data(f"{name}/{filename}")
            require(timing["n_samples"] == 200, "incomplete timing")
            row.update(ms=timing["ms_per_sample"], kv=timing["mean_kv_kb"])
        if group in VALIDATION_JOBS:
            job = VALIDATION_JOBS[group][SEEDS.index(seed)]
            log, = (e.root / "logs").glob(f"*_{job}.out")
            require("outputs/" + name in log.read_text(), f"wrong validation log for {name}")
            value, = re.findall(r"\[epoch 3\] Val \(n=500\): E2E Ans=([\d.]+)%", log.read_text())
            row["dev"] = float(value)/100
        return row


def comparisons(e, measure, groups, ds="gsm8k"):
    main, traces = [], []
    population = groups is C1
    for group in groups:
        cohort = group.startswith("m3_")
        codec = None
        if cohort and ds != "gsm8k" and "_gen_" in group:
            codec = group.replace("_gen_", "_codec_")
        elif group == "m3_route_b_10ep":
            codec = "m2_compute_aware_b12_4"
        elif not cohort and not population and groups[group] is not None:
            codec = CODECS[groups[group]]
        multi = cohort or population or (group in M2 and (codec is None or group.endswith("_b12_4")))
        records = [measure.record(group, s, ds, codec) for s in (SEEDS if multi else SEEDS[:1])]

        def show(key):
            values = [r.get(key) for r in records]
            if all(v is None for v in values):
                return "—"
            require(None not in values, f"missing seed for {group} {key}")
            if key in ("parsed", "gold", "pred"):
                return "/".join(map(str, values))
            return summary(values, population=population, seeds=key=="test", percent=key not in ("L", "ms", "kv"))

        status = "[PARTIAL]" if group == "m3_nocot_10ep" else "[ARTIFACT]"
        label = f"`{group}` {status}"
        if ds == "prosqa":
            label += " · HOLD"
        elif cohort:
            label += " · [replay](#active-replacements)"
        cells = [label, show("test"), show("L")]
        if not cohort and not population:
            cells.insert(1, show("dev"))
        if ds == "gsm8k":
            cells.extend(map(show, ("svamp", "hard", "parsed", "ma")))
            if cohort:
                cells[-3] += " [PARTIAL]"
                cells.append(show("symbolic"))
        if cohort or groups is M2 or groups is EXTRA:
            cells.extend(map(show, ("ms", "kv")))
        main.append(cells)
        if "ceiling" in records[0]:
            traces.append([label.split(" · ")[0], *map(show, ("ceiling", "tf", "fr", "full", "all", "valid", "gold", "pred"))])
    headers = ["Run prefix", "Test answer (seed order)", "#L"]
    if not cohort and not population:
        headers.insert(1, "Final dev")
    if ds == "gsm8k":
        headers += ["SVAMP", "GSM-Hard", "Hard parsed", "MultiArith"]
        if cohort:
            headers += ["GSM-Symbolic¹"]
    if cohort or groups is M2 or groups is EXTRA:
        headers += ["ms/ex", "KV KB"]
    e.table(headers, main)
    if traces:
        e.table(["Run prefix", "Test ceiling", "TF", "FR", "StepFull", "ProbAll", "Valid", "Gold steps", "Predicted steps"], traces)


def track_m(e):
    m = Measurements(e)
    e.heading(4, "C1 identical-token control", "Three training seeds, population SD (ddof=0). Job 1087305 "
              "[ARTIFACT] covers the identical-token sweep. Use the per-run GSM8K and OOD files plus the "
              "Decimal rescore. Original batch and precision parity remain unverified.",
              "Compare each identical-token baseline to its corresponding C1 run. The small differences "
              "do not establish an advantage across training seeds.")
    comparisons(e, m, C1)
    codec_table(e)
    e.lines.extend(["**M1 CoLaR generators** · One seed, final dev answers from the epoch-three logs "
                    "1087063 and 1090179 [ARTIFACT]. The causal_q comparison is optional in the plan. "
                    "Test results use BF16 refresh 1109036 [ARTIFACT]. Historical question truncation limits the comparison.", ""])
    comparisons(e, m, M1)
    e.heading(6, "M2 matched latent budget", "Three training seeds with sample SD (ddof=1) for CoLaR and "
              "Compute-Aware Codec-Gen. The remaining rows are single-seed pilots. Generator jobs 1095065, 1099048, "
              "1099050, 1099051, 1099049, 1104546, 1099377, 1095049, 1095876, 1095877, 1095013, "
              "1095050, 1095040 and 1095048 [ARTIFACT]. EOS probe job "
              "1160061 [ARTIFACT] used a V100 FP16 backbone with an FP32 probe. "
              "Timing uses 200 examples per available seed from efficiency_bs1, except c=5 from efficiency_gsm8k. "
              "Historical batch sizes and devices varied. Only recorded final validation results are shown.",
              "Compare three-epoch answer quality, latent count and step recovery. Similar latent counts "
              "do not establish matched wall time. [UNVERIFIED] Three-epoch faithful CODI has no scheduled replacement.")
    comparisons(e, m, M2)
    e.lines.extend(["**[POST-PLAN EXTENSION]** · Single-seed chunking and budget pilots. "
                    "Jobs 1121101, 1122503, 1120747, 1120748, 1122500, 1122643 and 1122843 [ARTIFACT]. "
                    "Earlier non-EOS probes are excluded.", ""])
    comparisons(e, m, EXTRA)
    e.heading(7, "M3 logic", "Three training seeds, sample SD (ddof=1). ProntoQA v2 uses 800 examples. "
              "ProsQA uses 500. V100 EOS probe jobs 1157557 and 1159954 [ARTIFACT] cover ProntoQA. "
              "ProsQA timing uses A100 BF16 bs=1, n=200, job 1139447 [ARTIFACT].",
              "The shortcut screen only covers tested heuristics. Hold ProsQA comparisons. "
              "ProntoQA answers and timing have replacements. Neither task has corrected CODI training queued.")
    common = ("cot", "nocot", "mtp_c5", "colar7", "colar_ca_b12_4")
    for ds, prefix, n in (("prontoqa", "prontoqa_v2", 800), ("prosqa", "prosqa", 500)):
        audit = e.data(ds + "_shortcut_audit")
        require(audit["n"] == n and audit["shortcut_free"] is (ds == "prontoqa"), "shortcut status changed")
        verdict = "PASS" if audit["shortcut_free"] else "**FAIL · diagnostic only**"
        e.lines.extend([f"**{prefix}** · Best prompt-only heuristic {rate(audit['max_prompt_heuristic_acc']):.2%} "
                        f"on {n} test items. {verdict}.", ""])
        comparisons(e, m, [f"m3_{prefix}_{name}_15ep" for name in (*common, "rap_gen", "rb_gen")], ds)
    e.heading(8, "M3 GSM8K-Aug", "Three training seeds, sample SD (ddof=1). Fixed-regex CoT from "
              "1149504 [ARTIFACT], No-CoT SVAMP and MultiArith "
              "from 1160062 [ARTIFACT] on V100 FP16. A100 BF16 bs=1 timing uses 200 examples "
              "(1139440 [ARTIFACT]). EOS probes use 1157556, 1159955, 1159956 and 1159957 [ARTIFACT].",
              "CoT scored above Compute-Aware Codec-Gen on the saved test evaluations. Batch and grader "
              "differences limit close comparisons. Corrected CODI is [pending review](#active-replacements). "
              "No legacy CODI seed contributes to these means.")
    e.lines.extend(["**[PARTIAL] Reused files.** Job 1154743 failed during ProntoQA proof formatting "
                    "after saving No-CoT ID and M3 GSM-Hard results. The successful follow-up reused them. "
                    "The [replacement jobs](#active-replacements) cover these cells. Do not cite them as fresh runs.", ""])
    comparisons(e, m, [f"m3_{name}_10ep" for name in (*common, "colar7_c4", "route_b")])
    e.lines.extend(["¹ [POST-PLAN EXTENSION] GSM-Symbolic accuracy over 5,000 items per seed from "
                    "`outputs/gsm_symbolic_eval/gsm_symbolic_merged_m3_sched.json`. Jobs 1160257, "
                    "1160258, 1160259 and 1160260 [ARTIFACT]. Excluded from replacement coverage.", ""])


def diagnostics(e):
    e.heading("8a", "Gatekeeper [POST-PLAN EXTENSION]", "Route B s0, GSM8K, V100 FP16. "
              "Source `outputs/m3_route_b_10ep_s0_gatekeeper_diag.json`. Batch and launch ID unverified.",
              "Token-exact chunk recovery conditions on availability or a clean prefix. "
              "The conditional rates cannot be read as full-trace accuracy.")
    chunks = e.data("m3_route_b_10ep_s0_gatekeeper_diag")["part1_chunk_tf_vs_fr"]
    rows = []
    for part in ("expr", "res"):
        d = chunks[part]["overall"]
        rows.append([part + " [ARTIFACT]", d["n"], f"{d['ceiling_tok_acc']:.2%}", f"{d['tf_tok_acc']:.2%}",
                     *[f"{d[k+'_tok_acc']:.2%} ({d[k+'_n']})" for k in ("fr_present", "fr_prefix_clean")]])
    e.table(["Chunk", "Gold", "Ceiling", "TF", "FR present (n)", "FR clean prefix (n)"], rows)

    e.heading("8b", "Error overlap [POST-PLAN EXTENSION]", "Job 1115846 [ARTIFACT], BF16, "
              "`outputs/pre_arch_diagnostics.json`, three Route B seeds over the same 1,319 problems.",
              "Each example contributes once to a seed pair. Pair agreement cannot establish independence.")
    overlap = e.data("pre_arch_diagnostics")["diag6_three_seed_error_overlap"]
    require(overlap["n_problems"] == 1319, "wrong overlap split")
    rows = []
    for k, v in overlap["pairwise"].items():
        counts = [v[key] for key in ("both_right", "only_a_wrong", "only_b_wrong", "both_wrong")]
        require(sum(counts) == 1319, "incomplete pair")
        rows.append([k + " [ARTIFACT]", *counts])
    e.table(["Pair A/B", "Both correct", "Only A wrong", "Only B wrong", "Both wrong"], rows)

    e.heading("8c", "Paired fallback [POST-PLAN EXTENSION]", "Job 1149504 [ARTIFACT], A100 BF16. "
              "Use `outputs/cot_verified_flagged_split_fixed_regex.json` and the all-valid threshold.",
              "This pairs Route B and CoT by training seed. The check uses extracted Route B answers and raw CoT text. Coverage alone cannot predict the accuracy "
              "or latency of switching to CoT for flagged answers.")
    cascade = e.data("cot_verified_flagged_split_fixed_regex")
    grade.check_cascade(cascade)
    s = cascade["statistics"]["same_seed_paired"]["valid_frac_eq_1.00"]
    rows = []
    for seed in SEEDS:
        d = s["per_seed"][seed]
        n, m = int(d["n_accepted"]), int(d["n_flagged"])
        acc = (n*d["rb_acc_accepted"] + m*d["cot_acc_flagged"])/1319
        require(n+m == 1319 and math.isclose(acc, d["empirical_cascade_acc"]), "unpaired fallback")
        rows.append([seed + " [ARTIFACT]", n, m, f"{acc:.2%}", f"{d['cot_acc_all']:.2%}"])
    e.table(["Seed", "Accepted", "Flagged", "Empirical cascade", "CoT"], rows)

    e.heading("8d", "Single-slot causal interventions [POST-PLAN EXTENSION]", "A100 BF16 s0. "
              "GSM8K jobs 1151223, 1144342, 1145123 and 1145124 [ARTIFACT]. Source "
              "`outputs/causal_audit/summary.json`. CODI omitted.",
              "Flip rates count interventions, including repeat interventions on one problem. "
              "A changed answer alone cannot show faithful reasoning.")
    research = e.data("causal_audit/summary")["rq1"]
    rows = []
    for key in ("gsm8k_cot", "gsm8k_route_b", "gsm8k_colar_ca", "gsm8k_colar_c5"):
        for arm in ("mean_step", "zero"):
            v = research[key][arm]["overall"]
            rows.append([key + " [ARTIFACT]", arm, v["n"], *[f"{rate(v[k]):.2%}" for k in ("flip", "r_to_w", "w_to_r")]])
    e.table(["Model", "Intervention", "n", "Flip", "Right to wrong", "Wrong to right"], rows)

    e.heading("8e", "Multi-slot redundancy [POST-PLAN EXTENSION]", "A100 BF16 bs=1. "
              "Jobs 1145187, 1148980 and 1150940 [ARTIFACT]. Three training seeds, sample SD (ddof=1). "
              "Inputs under `outputs/causal_audit/redundancy_step2/` use var_decomp and all_slot.",
              "Variance shares use the balanced six-slot subset. Interventions use the full split "
              "(GSM8K 1,319 or ProsQA 500). The ProsQA shortcut caveat applies throughout.")
    rows, ablations = [], []
    records = grade.reviewed()
    base = "causal_audit/redundancy_step2/"
    for key in ("gsm8k_route_b", "gsm8k_colar_ca", "gsm8k_colar_c5", "prosqa_route_b", "prosqa_colar_ca"):
        n = 1319 if key.startswith("gsm8k") else 500
        parts, arms = [], []
        for i, seed in enumerate(SEEDS):
            v = e.data(base + f"var_decomp/{key}_{seed}")
            a = e.data(base + f"all_slot/{key}_{seed}_meta")
            for record in (v, a):
                require(record["seed"] == i and record["dataset"]+"_"+record["model"] == key, "wrong ablation")
            part = v["views"]["hook_space"]["slices"]["balanced_L6_exact"]
            require(v["n_test"] == n and part["n_pairs"] == 6*part["n_examples"], "invalid L6 subset")
            parts.append(part)
            rescored = {}
            for arm in grade.ARMS:
                raw = records[base + f"all_slot/{key}_{seed}_{arm}.jsonl"]
                require(answer(a["summary"][arm], n, "acc") == raw["saved"]/n, "incorrect ablation source")
                rescored[arm] = raw["correct"]/n
            arms.append(rescored)
        rows.append([key + " [ARTIFACT]", "/".join(str(x["n_examples"]) for x in parts),
                     *[summary([x[k] for x in parts]) for k in ("share_time", "share_inst", "share_resid")]])
        ablations.append([key + " [ARTIFACT] · regraded", *[summary([a[k] for a in arms]) for k in grade.ARMS]])
    e.table(["Model", "n by seed", "Time", "Instance", "Residual"], rows)
    e.table(["Model", "Base", "Strip", "Val", "Val matched", "Train", "Train matched", "Zero", "Zero matched"], ablations)

    e.heading("8f", "Semantic edits and gradient diagnostics [POST-PLAN EXTENSION]",
              "V100 FP16. Semantic edits use 1156342, 1160525 and 1160526 [ARTIFACT] from "
              "`outputs/rank3_semantic_edit_fp16_20261227/summary_3seed_semantic_edit.json`.",
              "Uptake uses eligible edits. Counterfactual outcomes use unique target cases. Gradient "
              "dimensions describe the cached trajectory only. Other diagnostic slices remain unverified.")
    sem = e.data("rank3_semantic_edit_fp16_20261227/summary_3seed_semantic_edit")["per_seed_fp16"]
    e.table(["Seed", "Eligible", "Unique target", "Local uptake", "Faithful answer", "Copied operand error"],
            [[s + " [ARTIFACT]", d["n_eligible"], d["n_unique_y_cf"], f"{d['local_uptake_semantic']:.2%}",
              f"{d['faithful_e2e_rate']:.2%}", f"{d['oce_rate']:.2%}"] for s, d in sem.items()])
    rows = []
    for ds in ("gsm8k", "prosqa"):
        for method in ("route_b", "colar_ca", "colar_c5"):
            name = ds + "_" + method
            data = e.data("rank5_grad_subspace_20261227/" + name)
            for space, values in data["spaces"].items():
                v = values["diagnostics_l6"]["gold"]
                require(v["energy_threshold"] == .95 and set(v["n_by_t"].values()) == {data["n_l6"]}, "gradient scope")
                rows.append([name + " [ARTIFACT]", data["slurm_job_id"], space, data["n_l6"], v["D"],
                             f"{statistics.mean(v['k_by_t'].values()):.2f}"])
    e.table(["Model", "Job", "Space", "n at L=6", "Width", "Mean dimensions at 95% gold gradient energy"], rows)


def rebuild(root, sources):
    e = Evidence(root, sources)
    e.lines.extend([START, "",
        "**[ARTIFACT] means the recorded measurement was recovered from disk.** The artifact-host "
        "verifier rebuilds these tables from the [source manifest](configs/metric_sources.sha256). "
        "Historical training revisions and complete launch metadata remain UNVERIFIED unless separately "
        "reviewed. [PARTIAL] identifies incomplete evidence. A dash means unavailable or inapplicable.", "",
        *grade.describe_review(),
        "The [replacement register](#active-replacements) covers only the listed measures. "
        "A replay checks frozen weights. It cannot recover the historical training code. "
        "See the [archived tables and original notes](results_log_archive.md#pre-certification-snapshot-1624a13) "
        "for other slices, superseded numbers and prior interpretations. They remain outside current claims.", "",
        "**Reading Tables 4–8.** Run prefixes expand to seed directories under `outputs/` "
        "with suffixes `_s0`, `_s1`, `_s2` in that order. Single-seed rows use s0. "
        "Test answer is full-split accuracy. #L is mean latent forward steps. "
        "GSM8K-Aug n=1,319, SVAMP n=300, GSM-Hard n=1,319 and MultiArith n=180 including duplicates. "
        "GSM-Hard regrades raw predictions behind the summary assembled by 1156580 [ARTIFACT], A100 MIG BF16 batch 32, exact Decimal, "
        "`outputs/audit_rescores_20261225/gsm_hard_summary.json`. Parse failures stay in the denominator. Hard parsed and accuracy use the current parser.", "",
        "TF and FR are step-exact scores. StepFull uses gold steps, ProbAll uses problems and Valid uses "
        "predicted steps. Gold and predicted counts are per seed. CoLaR ceilings are EOS probe estimates. "
        "Codec ceilings come from the corresponding saved test reconstruction. "
        "Per-run metrics, OOD and probe filenames are listed in the manifest. "
        "The [extraction code](scripts/result_evidence.py) maps each metric to its source. "
        "For M3 Route B on math the listed ceiling is the M2 12/4 codec reference by seed. "
        "Exact historical weight lineage remains unverified. "
        "Batch, parser or hardware parity across historical evaluations is unverified. "
        "Do not use historical math error categories to diagnose logic failures.", ""])
    verify_resume(root)
    track_a(e)
    track_m(e)
    diagnostics(e)
    return "\n".join(e.lines).rstrip() + "\n\n"
