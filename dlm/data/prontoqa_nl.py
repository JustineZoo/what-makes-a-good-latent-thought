"""Natural-language ProntoQA loader (Coconut 5-hop format) and prompt-only shortcut audit."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from dlm.data.gsm8k_aug import format_prompt

_NEG_QUERY_RE = re.compile(r"\bnot\b", re.I)
_QUERY_SPLIT_RE = re.compile(r"true\s+or\s+false\s*:\s*", re.I)
_QUERY_SUBJ_OBJ_RE = re.compile(
    r"\b([A-Za-z0-9_-]+)\s+is\s+(?:not\s+)?(?:(?:a|an|the)\s+)?([A-Za-z0-9_-]+)\.?",
    re.I,
)


@dataclass
class ProntoQANLExample:
    prompt: str
    question: str
    steps: List[str]
    answer: str
    target: str
    candidates: List[str]


def parse_prontoqa_nl_record(rec: Dict[str, object]) -> Optional[ProntoQANLExample]:
    """Parse Coconut prontoqa_{train,valid,test}.json or raw Saparov ProntoQA entries."""
    if "test_example" in rec and isinstance(rec["test_example"], dict):
        rec = rec["test_example"]  # raw ProntoQA wrapper

    if "query" in rec and "question" in rec and rec["query"]:
        question = f"{str(rec['question']).strip()} {str(rec['query']).strip()}".strip()
    else:
        question = str(rec.get("question", rec.get("input", ""))).strip()

    if "steps" in rec:
        raw_steps = rec["steps"]
        if isinstance(raw_steps, str):
            steps = [s.strip() for s in raw_steps.split("\n") if s.strip()]
        else:
            steps = [str(s).strip() for s in raw_steps if str(s).strip()]
    elif "chain_of_thought" in rec:
        cot = [str(s).strip() for s in rec.get("chain_of_thought", []) if str(s).strip()]
        steps = [" ".join(cot[i : i + 2]) for i in range(0, len(cot), 2)]
    else:
        steps = []

    raw_ans = str(rec.get("answer", rec.get("target", ""))).strip().rstrip(".")
    if "####" in raw_ans:
        raw_ans = raw_ans.split("####")[-1].strip()
    if raw_ans.lower() in ("true", "false"):
        ans = raw_ans.capitalize()
    else:
        ans = raw_ans
    if not question or not ans:
        return None

    prompt = format_prompt(question)
    step_str = " ".join(steps)
    target = f"{step_str}\n#### {ans}" if step_str else f"#### {ans}"
    return ProntoQANLExample(
        prompt=prompt,
        question=question,
        steps=steps,
        answer=ans,
        target=target,
        candidates=["True", "False"],
    )


def load_prontoqa_nl_split(
    split: str = "test",
    local_path: Optional[str] = None,
) -> List[ProntoQANLExample]:
    """Load natural-language ProntoQA examples from a JSON/JSONL file."""
    path = Path(local_path or f"data/prontoqa/prontoqa_{split}.json")
    if not path.exists():
        raise FileNotFoundError(f"ProntoQA split file not found: {path}")

    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        payload = json.loads(path.read_text())
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict) and split in payload:
            rows = payload[split]
        elif isinstance(payload, dict) and "data" in payload:
            rows = payload["data"]
        elif isinstance(payload, dict):
            rows = list(payload.values())
        else:
            rows = []

    out: List[ProntoQANLExample] = []
    for r in rows:
        ex = parse_prontoqa_nl_record(r)
        if ex is not None:
            out.append(ex)
    return out


def audit_prontoqa_nl_shortcuts(examples: Sequence[ProntoQANLExample]) -> Dict[str, object]:
    """Check binary label balance, negation cues, and mention-count shortcuts vs 50% chance."""
    n = len(examples)
    if n == 0:
        raise ValueError("Cannot audit an empty ProntoQA example list")

    chance = 0.5
    true_count = 0
    neg_cue_hits = 0
    no_neg_true_hits = 0
    mention_hits = 0

    for ex in examples:
        gt = ex.answer.strip().lower()
        is_true = gt == "true"
        if is_true:
            true_count += 1

        if _QUERY_SPLIT_RE.search(ex.question):
            parts = _QUERY_SPLIT_RE.split(ex.question)
            premise = parts[0].strip()
            tail = parts[-1].strip()
        else:
            q_stripped = ex.question.strip().rstrip(".?!")
            premise, _, tail = q_stripped.rpartition(".")
            premise = premise.strip()
            tail = tail.strip()
        has_neg = bool(_NEG_QUERY_RE.search(tail))
        # Heuristic 1: 'not' in query -> False; else True (and reverse)
        pred_neg_false = "false" if has_neg else "true"
        if pred_neg_false == gt:
            neg_cue_hits += 1
        if ("true" if has_neg else "false") == gt:
            no_neg_true_hits += 1

        # Heuristic 2: queried predicate present in premise -> True
        m = _QUERY_SUBJ_OBJ_RE.search(tail)
        premise_lower = premise.lower()
        if m is not None:
            obj_tok = m.group(2).lower()
            pred_men = "true" if re.search(rf"\b{re.escape(obj_tok)}\b", premise_lower) else "false"
        else:
            pred_men = "true"
        if pred_men == gt:
            mention_hits += 1

    true_rate = true_count / n
    majority_acc = max(true_rate, 1.0 - true_rate)
    neg_cue_acc = max(neg_cue_hits / n, no_neg_true_hits / n)
    mention_acc = max(mention_hits / n, 1.0 - (mention_hits / n))
    max_heuristic = max(majority_acc, neg_cue_acc, mention_acc)

    return {
        "n": n,
        "random_chance_floor": chance,
        "true_rate": true_rate,
        "majority_class_acc": majority_acc,
        "query_negation_cue_acc": neg_cue_acc,
        "predicate_mention_acc": mention_acc,
        "max_prompt_heuristic_acc": max_heuristic,
        "shortcut_gap": max_heuristic - chance,
        "shortcut_free": (max_heuristic - chance) <= 0.05,
    }
