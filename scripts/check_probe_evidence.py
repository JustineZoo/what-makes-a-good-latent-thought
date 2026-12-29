"""Verify EOS score transcripts and the offline unified-probe width comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from scripts import check_offline_results as offline, current_runs as run, frozen_eval as frozen
from scripts import result_status as status, review_metrics as metrics
from scripts.current_runs import require

RECORD = Path("configs/probe_evidence.json")
# (training curve, per-seed score lines). The cache scheme is shared across M2/M3.
SCHEMES = {
    "fixed_c5_cp6": ("1159956", "m2_colar_7mod_c5", "m3_colar7_10ep"),
    "fixed_c4_cp6": ("1159957", "m2_colar_7mod_c4", "m3_colar7_c4_10ep"),
    "ca_b12_4": ("1157556", "m2_colar_ca_b12_4", "m3_colar_ca_b12_4_10ep"),
}


def source():
    return metrics.source_pin(["scripts/check_probe_evidence.py", "scripts/replay_probe_width.py",
                               "scripts/check_offline_results.py", "scripts/check_probe_padding.py",
                               "scripts/run_unified_colar_probe.py", "scripts/frozen_eval.py",
                               "scripts/review_metrics.py", "scripts/current_runs.py",
                               frozen.MANIFEST, status.PROBE_RECORD, "configs/offline_review.json",
                               "configs/metric_sources.sha256", *sorted(Path("dlm").rglob("*.py"))])


def score_line(name, obj, n, steps):
    """Check the extra diagnostics and independently rebuild the printed score line."""
    tail = obj["tail_diagnostics"]
    require(obj["eos_stop"] is True and obj["fixed_out_len"] == 192 and tail["n_examples"] == n,
            "unexpected EOS protocol")
    ratio, junk, hit = (tail[k] for k in ("n_pred_over_n_gold", "trailing_junk_count", "n_hit_eos"))
    for key, stage, short in (("recon", "reconstruction_ceiling", "reconstruction"),
                              ("tf", "teacher_forced", "teacher_forced"), ("fr", "free_running", "free_running")):
        offline.check_score(obj[stage], n, Counter())
        d = obj[short + "_decodability"]
        offline.check_rates(d, n, steps)
        require(ratio[key] == d["n_pred_steps"]/steps and
                all(type(x) is int and 0 <= x <= n for x in (junk[key], hit[key])), "wrong tail count")
        if key != "fr":
            offline.check_rates(obj[key + "_gold_len_diag"], n, steps)
    r, t, f = (obj[k]["step_exact_accuracy"] for k in ("reconstruction_ceiling", "teacher_forced", "free_running"))
    drops = dict(reconstruction_drop=max(0., 1-r), generation_drop=max(0., r-f), total_step_drop=max(0., 1-f))
    require(obj["error_decomposition"] == drops, "wrong probe decomposition")
    fr, rec = obj["free_running_decodability"], obj["reconstruction_decodability"]
    return (f"[{name} (EOS)] Probe Ceil={r*100:.2f}% | TF={t*100:.2f}% | FR={f*100:.2f}% "
            f"| StepFullDecod={fr['full_step_decodability']*100:.2f}% "
            f"| ProbAllSteps={fr['problem_full_step_decodability']*100:.2f}% "
            f"| ValidStep={fr['valid_step_rate']*100:.2f}% "
            f"| n_pred/n_gold(R/FR)={ratio['recon']:.3f}/{ratio['fr']:.3f} "
            f"| junk(R/FR)={junk['recon']}/{junk['fr']} | hit_eos(R/FR)={hit['recon']}/{hit['fr']} "
            f"| R_probAll={rec['problem_full_step_decodability']*100:.2f}% "
            f"(ReconDrop={drops['reconstruction_drop']*100:.2f}%, GenDrop={drops['generation_drop']*100:.2f}%)")


def eos(root):
    files, logs, rows, caches = {}, {}, {}, {}
    pins = {k: v for v, k in (s.split("  ", 1) for s in Path("configs/metric_sources.sha256").read_text().splitlines())}

    def read(p):
        files[str(p.relative_to(root))] = run.sha_file(p)
        return p.read_text()

    def transcript(job):
        if job not in logs:
            path, = (root / "logs").glob(f"*_{job}.out")
            out, err = read(path), read(path.with_suffix(".err"))
            label = path.stem.rsplit("_", 1)[0]
            require(f"(JobID={job})" in out and "GPU=Tesla V100" in out and "Backbone=FP16 Probe=FP32" in out
                    and f"=== {label} DONE ===" in out and not re.search("Traceback|RuntimeError|out of memory", err),
                    f"unconfirmed EOS transcript {job}")
            logs[job] = out
        return logs[job]

    def cohort(group, scheme, trainer, jobs, logic=False):
        ds, n, steps, budget = ("prontoqa", 800, 8800, 8000) if logic else ("gsm8k", 1319, 4282, 20000)
        key = f"{ds}/probe_{scheme}_L192_s{budget}_nl4_09a3e243_eos"
        prefix = key.split("/")[1]
        curve = re.findall(rf"\[{prefix}\] step\s+(\d+)/{budget} \| loss=(\S+)", transcript(trainer))
        require([int(i) for i, _ in curve] == [1, *range(1000, budget+1, 1000)] and
                all(math.isfinite(float(loss)) for _, loss in curve), "missing or nonfinite probe curve")
        for seed, job in enumerate(jobs):
            name = f"{group}_s{seed}"
            rel = Path("outputs") / name / f"probe_decomposition_eos_s{budget}.json"
            obj = json.loads(read(root / rel))
            require(files[str(rel)] == pins[str(rel)], f"changed summary {rel}")
            score = score_line(name, obj, n, steps)
            out = transcript(job)
            require(out.count(f"Loading Phase2CoLaR for {name} (ds={ds})") == 1 and
                    [line.strip() for line in out.splitlines() if f"[{name} (EOS)]" in line] == [score],
                    f"unmatched score line {name}")
            if job != trainer:
                require(any(line.startswith("GPU=") and "CacheReuse=" in line and
                            trainer in line.split("CacheReuse=")[1].split("/") for line in out.splitlines()),
                        f"missing reuse declaration {job}")
            rec = metrics.digest([obj[k] for k in ("reconstruction_ceiling", "reconstruction_decodability",
                                                    "recon_gold_len_diag")])
            require(caches.setdefault(key, rec) == rec, f"different reconstruction under {key}")
        rows[group] = dict(training_log=trainer, scoring_logs=jobs, scheme=key)

    for scheme, (job, m2, m3) in SCHEMES.items():
        cohort(m2, scheme, job, ["1160061"]*3)
        cohort(m3, scheme, job, [job] + (["1159955"] if scheme == "ca_b12_4" else [job])*2)
    for scheme, group in (("fixed_c5_cp6", "colar7"), ("ca_b12_4", "colar_ca_b12_4")):
        cohort(f"m3_prontoqa_v2_{group}_15ep", scheme, "1157557", ["1157557", "1159954", "1159954"], True)
    require(sum(out.count("(EOS)] Probe Ceil=") for out in logs.values()) == 24, "unexpected score count")
    return dict(files=metrics.digest(files), cohorts=rows, reconstructions=caches)


def compare_rows(rows):
    """Paired effects by nonempty trace, using the same order for each width."""
    for i, r in enumerate(rows):
        width = max(s["length"] for s in rows[i//8*8:i//8*8+8])
        require(r["index"] == i and r["width"] == width and 0 < r["length"] <= width <= 192,
                "invalid trace order or batch width")
        require(0 <= r["prefix_changes"] <= r["length"] and
                all(0 <= r[k] <= 1 for k in ("solo", "batch", "trimmed")), "invalid counts or score")
        require(r["prefix_changes"] or r["solo"] == r["trimmed"], "same prefix scored differently")
        require(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("solo_hash", "batch_hash")),
                "missing prediction hash")
    return dict(n=len(rows), paired_sha256=metrics.digest(rows),
                **{k: math.fsum(r[k] for r in rows)/len(rows) for k in ("solo", "batch", "trimmed")},
                padded=sum(r["width"] > r["length"] for r in rows),
                same_width_changes=sum(r["width"] == r["length"] and r["solo_hash"] != r["batch_hash"]
                                       for r in rows),
                changed_prefix=sum(r["prefix_changes"] > 0 for r in rows),
                improved=sum(r["batch"] > r["solo"] for r in rows),
                worsened=sum(r["batch"] < r["solo"] for r in rows),
                trim_changes=sum(r["trimmed"] != r["batch"] for r in rows))


def widths(trials, pilot):
    factors = {}
    previous = run.read(Path("configs/offline_review.json"))["padding"]
    for c in frozen.FACTORS:
        trial = run.read(trials / f"f{c}.json")
        small = run.read(pilot / f"pad{c}.json")
        require(trial["factor"] == c and trial["checkpoint"] == previous[str(c)]["checkpoint"]
                and metrics.digest(small) == previous[str(c)]["raw_digest"], "changed factor or control")
        require(all(trial[k] == small[k] for k in ("torch", "tokenizer")), "changed CPU environment")
        rows = trial["rows"]
        require(len(rows) == 1301 and all(r[k] == s[k] for r, s in zip(rows, small["rows"])
                for k in ("length", "width", "solo", "batch", "solo_hash", "batch_hash")),
                "initial direct-projection control failed")
        factors[str(c)] = compare_rows(rows)
    return factors


def check_disk(root):
    require(eos(root) == run.read(RECORD)["eos"], "changed EOS files or transcripts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    record = dict(source=source(), eos=eos(args.root), widths=widths(args.trials, args.pilot))
    if args.candidate:
        print(json.dumps(record, indent=2))
    else:
        require(record == run.read(RECORD), "changed probe evidence")
        print("Probe transcript and CPU reconstruction checks matched. Execution remains unverified.")
