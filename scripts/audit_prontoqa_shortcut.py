"""Run the M3 natural-language ProntoQA prompt-only shortcut audit and save report to outputs/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dlm.data.prontoqa_nl import audit_prontoqa_nl_shortcuts, load_prontoqa_nl_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--local-path", default=None)
    p.add_argument("--out", default="outputs/prontoqa_shortcut_audit.txt")
    args = p.parse_args()

    examples = load_prontoqa_nl_split(split=args.split, local_path=args.local_path)
    res = audit_prontoqa_nl_shortcuts(examples)

    lines = [
        "============================================================",
        f" ProntoQA NL Prompt-Only Shortcut Audit (split={args.split}, n={res['n']})",
        "============================================================",
        f"Random Chance Floor           : {res['random_chance_floor']*100:6.2f}%",
        f"True Label Rate / Majority    : {res['true_rate']*100:6.2f}% / {res['majority_class_acc']*100:6.2f}%",
        f"Query Negation-Cue Heuristic  : {res['query_negation_cue_acc']*100:6.2f}%",
        f"Predicate Mention Heuristic   : {res['predicate_mention_acc']*100:6.2f}%",
        f"Max Prompt-Only Heuristic     : {res['max_prompt_heuristic_acc']*100:6.2f}% (gap={res['shortcut_gap']*100:+.2f} pp)",
        f"Verdict                       : {'PASS (Shortcut-Free)' if res['shortcut_free'] else 'WARNING (Shortcut Detected)'}",
        "============================================================",
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)
    out_path.with_suffix(".json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
