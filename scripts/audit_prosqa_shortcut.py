"""Run the Phase 2d ProsQA prompt-only shortcut audit and save report to outputs/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dlm.data.prosqa import (
    audit_prosqa_shortcuts,
    check_split_disjointness,
    load_prosqa_split,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--local-path", default=None)
    p.add_argument("--train-path", default=None)
    p.add_argument("--val-path", default=None)
    p.add_argument("--test-path", default=None)
    p.add_argument("--min-train-unique-ratio", type=float, default=0.95)
    p.add_argument("--skip-overlap-check", action="store_true")
    p.add_argument("--hf-repo", default="whynlp/prosqa")
    p.add_argument("--out", default="outputs/prosqa_shortcut_audit.txt")
    args = p.parse_args()

    examples = load_prosqa_split(split=args.split, local_path=args.local_path, hf_repo=args.hf_repo)
    res = audit_prosqa_shortcuts(examples)

    base_dir = Path(args.local_path).parent if args.local_path else Path("data/prosqa")
    split_paths = {
        "train": Path(args.train_path) if args.train_path else base_dir / "prosqa_train.json",
        "valid": Path(args.val_path) if args.val_path else base_dir / "prosqa_valid.json",
        "test": Path(args.test_path) if args.test_path else base_dir / "prosqa_test.json",
    }
    disjoint = None
    per_split: dict[str, dict[str, object]] = {}
    if not args.skip_overlap_check:
        loaded_splits = {}
        for name, sp in split_paths.items():
            if name == args.split and args.local_path is not None:
                loaded_splits[name] = examples
            elif sp.exists():
                loaded_splits[name] = load_prosqa_split(split=name, local_path=str(sp), hf_repo=args.hf_repo)
        for name, s_exs in loaded_splits.items():
            if s_exs:
                per_split[name] = res if name == args.split else audit_prosqa_shortcuts(s_exs)
        if len(loaded_splits) >= 2 or "train" in loaded_splits:
            disjoint = check_split_disjointness(
                loaded_splits, min_train_unique_ratio=args.min_train_unique_ratio
            )
            res["split_disjointness"] = disjoint
    if per_split:
        res["per_split_shortcuts"] = {k: v for k, v in per_split.items() if k != args.split}
        res["per_split_shortcuts"][args.split] = {
            k: v for k, v in res.items() if k not in ("split_disjointness", "per_split_shortcuts")
        }

    ov_lines = []
    disjoint_ok = True
    if disjoint is not None:
        disjoint_ok = bool(disjoint["disjoint_ok"])
        ov_str = ", ".join(f"{k}={v}" for k, v in disjoint["overlaps"].items()) or "none"
        tr_uniq = (
            f"{disjoint['unique_counts']['train']}/{disjoint['counts']['train']} "
            f"({disjoint['train_unique_ratio']*100:.2f}%)"
            if "train" in disjoint["counts"]
            else "n/a"
        )
        ov_lines = [
            f"Cross-Split Overlaps          : {ov_str}",
            f"Train Unique Ratio            : {tr_uniq}",
            f"Disjointness Check            : {'PASS' if disjoint_ok else 'FAIL (LEAKAGE/TILING DETECTED)'}",
        ]

    split_summary_lines = []
    for name in ("train", "valid", "test"):
        if name in per_split:
            sr = per_split[name]
            split_summary_lines.append(
                f"  [{name:5s}, n={sr['n']:5d}] "
                f"freq={sr['premise_frequency_acc']*100:5.2f}% "
                f"min_freq={sr['premise_min_frequency_acc']*100:5.2f}% "
                f"obj={sr['diff_as_obj']*100:5.2f}% "
                f"omi={sr['diff_out_minus_in']*100:5.2f}% "
                f"first={sr['diff_first']*100:5.2f}% "
                f"max={sr['max_prompt_heuristic_acc']*100:5.2f}% "
                f"({'PASS' if sr['shortcut_free'] else 'FAIL'})"
            )
    if split_summary_lines:
        split_summary_lines = ["Per-Split Heuristic Summary   :"] + split_summary_lines

    all_splits_shortcut_free = bool(res["shortcut_free"]) and all(
        bool(sr["shortcut_free"]) for sr in per_split.values()
    )
    passed = all_splits_shortcut_free and disjoint_ok
    lines = [
        "============================================================",
        f" ProsQA Shortcut & Overlap Audit (split={args.split}, n={res['n']})",
        "============================================================",
        f"Random Candidate Chance Floor : {res['random_chance_floor']*100:6.2f}%",
        f"First-Candidate Position Bias : {res['first_candidate_acc']*100:6.2f}%",
        f"Second-Candidate Position Bias: {res['second_candidate_acc']*100:6.2f}%",
        f"Premise Mention-Frequency Bias: {res['premise_frequency_acc']*100:6.2f}%",
        f"Premise Min-Frequency Bias    : {res['premise_min_frequency_acc']*100:6.2f}%",
        f"Object-Count Bias (max dir)   : {res['diff_as_obj']*100:6.2f}% (min={res['diff_as_obj_min_acc']*100:5.2f}%, max={res['diff_as_obj_max_acc']*100:5.2f}%)",
        f"Out-Minus-In Bias (max dir)   : {res['diff_out_minus_in']*100:6.2f}% (max={res['diff_out_minus_in_max_acc']*100:5.2f}%, min={res['diff_out_minus_in_min_acc']*100:5.2f}%)",
        f"First-Mention Pos (max dir)   : {res['diff_first']*100:6.2f}% (latest={res['diff_first_latest_acc']*100:5.2f}%, earliest={res['diff_first_earliest_acc']*100:5.2f}%)",
        f"Max Prompt-Only Heuristic     : {res['max_prompt_heuristic_acc']*100:6.2f}% (gap={res['shortcut_gap']*100:+.2f} pp)",
        *split_summary_lines,
        *ov_lines,
        f"Verdict                       : {'PASS (Shortcut-Free)' if passed else 'FAIL (Shortcut or Leakage Detected)'}",
        "============================================================",
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)
    out_path.with_suffix(".json").write_text(json.dumps(res, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
