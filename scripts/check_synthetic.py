"""Verify per-depth BBH replay masks and compute equal-weight seed summaries."""
import hashlib
import json
from pathlib import Path
import re

from scripts.result_evidence import require, summary

ROOT = Path("outputs/verification_20261228_1919/bbh")
PINS = Path("configs/bbh_inputs.sha256")
REPORT = Path("configs/bbh_replay.json")
SEEDS = (12345, 12346, 12347)


def checkpoint_names():
    yield "AR", ["gen_ar_bbh_r32_k8", "gen_bbh_r32_k8_s1", "gen_bbh_r32_k8_s2"]
    for label, name in (("Larger head", "bighead"), ("Two passes", "2pass"), ("C3a", "refine")):
        yield label, [f"gen_ar_{name}_bbh_r32_25k_s{s}" for s in range(3)]


def validate(row):
    n = row["n"]
    require(n in (2048, 1) and row["reconstruction_n"] == 2048 and
            0 <= row["reconstructed"] <= 2048, "invalid trial count")
    bits = bytes.fromhex(row["correct_mask"])
    require(len(bits) == (n+7)//8 and (n > 1 or bits[0] in (0, 128)) and
            sum(b.bit_count() for b in bits) == row["correct"], "wrong correctness mask")
    require(all(re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("predictions", "prompts", "answers")),
            "invalid replay hash")


def collect(root=Path("."), *, replay_dir=None):
    inputs = {f"outputs/{k}.pt" for _, names in checkpoint_names() for k in names} | {"outputs/ae_bbh_r32_k8.pt"}
    pins = [line.split("  ", 1) for line in PINS.read_text().splitlines()]
    require({k for h, k in pins} == inputs and len(pins) == len(inputs)
            and len({h for h, k in pins}) == len(inputs), "wrong or repeated BBH inputs")
    for h, k in pins:
        with (root / k).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == h, f"changed input {k}")
    scores, raw, examples, versions = {}, {}, {}, set()
    for label, names in checkpoint_names():
        refine = label == "C3a"
        steps = (1, 4, 16) if refine else (None,)
        depths = (8, 4) if refine else (8, 4, 2, 1)
        for name in names:
            path = ROOT / (name + ".jsonl")
            content = ((root / path) if replay_dir is None else (replay_dir / path.name)).read_bytes()
            raw[str(path)] = hashlib.sha256(content).hexdigest()
            trials = {}
            for line in content.splitlines():
                row = json.loads(line)
                validate(row)
                key = (row["depth"], row["seed"], row["T"], row["n"])
                require(row["checkpoint"] == f"outputs/{name}.pt" and key not in trials, "wrong checkpoint or trial")
                ref = (row["prompts"], row["answers"], row["reconstructed"])
                require(examples.setdefault((key[0], key[1], key[3]), ref) == ref, "unpaired examples")
                trials[key] = row["correct"]
                versions.add(row["torch"])
            for t in steps:
                arm = f"C3a T={t}" if refine else label
                score = scores.setdefault(arm, {})
                for depth in depths:
                    values = [trials.pop((depth, seed, t, 2048)) for seed in SEEDS]
                    score.setdefault(str(depth), []).append(values)
                score.setdefault("single", []).append(trials.pop((8, SEEDS[0], t, 1)))
            require(not trials, "unexpected BBH trial")
    require(len(versions) == 1, "mixed torch versions")
    return dict(torch=versions.pop(), files=raw, scores=scores,
                reconstruction={str(d): [examples[d, s, 2048][2] for s in SEEDS] for d in (1, 2, 4, 8)})


def compare_repeat(weights_root, replay_dir):
    """Check a separately executed replay, including all single-example smoke rows."""
    reference = json.loads(REPORT.read_text())
    names = {Path(path).name for path in reference["files"]}
    require({p.name for p in replay_dir.glob("*.jsonl")} == names, "incomplete repeat")
    require(collect(weights_root, replay_dir=replay_dir) == reference, "repeat differs from saved evidence")
    return {name: hashlib.sha256((replay_dir / name).read_bytes()).hexdigest() for name in sorted(names)}


def render():
    data = json.loads(REPORT.read_text())
    lines = ["### Frozen BBH replay", "",
             "Table 2 follow-up on CPU FP32 with [weight hashes](configs/bbh_inputs.sha256) and "
             "[counts by checkpoint and evaluation seed](configs/bbh_replay.json). "
             "Each checkpoint pools three equal batches of 2,048 examples. "
             "Values show mean accuracy and population SD (ddof=0) across checkpoints labeled s0, s1 and s2. "
             "Depth 8 also lists each checkpoint. A dash means the depth was outside the recorded panel.", "",
             "| System | Depth 1 | Depth 2 | Depth 4 | Depth 8 |", "| --- | --- | --- | --- | --- |"]
    for label, result in data["scores"].items():
        values = [summary([sum(x)/6144 for x in result[d]], population=True, seeds=d == "8")
                  if d in result else "—" for d in "1248"]
        lines.append("| " + label + " [ARTIFACT] | " + " | ".join(values) + " |")
    lines += ["", "Evaluation seeds 12345, 12346 and 12347 restart at each depth. "
              "The replay retains compressed correctness masks in `outputs/verification_20261228_1919/bbh/`. "
              "Each checkpoint and refinement setting also has a separate bs=1 smoke example, excluded "
              "from the rates. Sampling noise and seed order limit comparison to the historical runs. "
              "This is an independent evaluation of the saved weights.", ""]
    return lines
