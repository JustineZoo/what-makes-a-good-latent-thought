"""Run the M3 natural-language ProntoQA prompt-only shortcut audit and save report to outputs/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dlm.data.prontoqa_nl import (
    audit_prontoqa_nl_shortcuts,
    check_split_disjointness,
    load_prontoqa_nl_split,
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
    p.add_argument("--out", default="outputs/prontoqa_shortcut_audit.txt")
    args = p.parse_args()

    examples = load_prontoqa_nl_split(split=args.split, local_path=args.local_path)
    res = audit_prontoqa_nl_shortcuts(examples)

    target_path = Path(args.local_path or f"data/prontoqa/prontoqa_{args.split}.json")
    base_dir = target_path.parent
    split_paths = {
        "train": Path(args.train_path) if args.train_path else base_dir / "prontoqa_train.json",
        "valid": Path(args.val_path) if args.val_path else base_dir / "prontoqa_valid.json",
        "test": Path(args.test_path) if args.test_path else base_dir / "prontoqa_test.json",
    }
    disjoint = None
    if not args.skip_overlap_check:
        loaded_splits = {}
        for name, sp in split_paths.items():
            if name == args.split and (args.local_path is not None or sp == target_path):
                loaded_splits[name] = examples
            elif sp.exists():
                loaded_splits[name] = load_prontoqa_nl_split(split=name, local_path=str(sp))
        if len(loaded_splits) >= 2 or "train" in loaded_splits:
            disjoint = check_split_disjointness(
                loaded_splits, min_train_unique_ratio=args.min_train_unique_ratio
            )
            res["split_disjointness"] = disjoint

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

    passed = bool(res["shortcut_free"]) and disjoint_ok
    lines = [
        "============================================================",
        f" ProntoQA NL Shortcut & Overlap Audit (split={args.split}, n={res['n']})",
        "============================================================",
        f"Random Chance Floor           : {res['random_chance_floor']*100:6.2f}%",
        f"True Label Rate / Majority    : {res['true_rate']*100:6.2f}% / {res['majority_class_acc']*100:6.2f}%",
        f"Query Negation-Cue Heuristic  : {res['query_negation_cue_acc']*100:6.2f}%",
        f"Predicate Mention Heuristic   : {res['predicate_mention_acc']*100:6.2f}%",
        f"Max Prompt-Only Heuristic     : {res['max_prompt_heuristic_acc']*100:6.2f}% (gap={res['shortcut_gap']*100:+.2f} pp)",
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
    if not disjoint_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
