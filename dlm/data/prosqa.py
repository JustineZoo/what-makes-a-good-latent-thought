"""Phase 2d: ProsQA loader and prompt-only shortcut audit."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from dlm.data.gsm8k_aug import format_prompt

_QUERY_RE = re.compile(r"Is\s+([A-Za-z0-9_-]+)\s+(?:an?|the)\s+([A-Za-z0-9_-]+)\s+or\s+(?:(?:an?|the)\s+)?([A-Za-z0-9_-]+)\?", re.I)


@dataclass
class ProsQAExample:
    prompt: str
    question: str
    steps: List[str]
    answer: str
    target: str
    candidates: List[str]


def extract_prosqa_candidates(question: str) -> List[str]:
    m = _QUERY_RE.search(question)
    if m:
        return [m.group(2).strip(), m.group(3).strip()]
    return []


def parse_prosqa_record(rec: Dict[str, object]) -> Optional[ProsQAExample]:
    question = str(rec.get("question", rec.get("input", ""))).strip()
    raw_steps = rec.get("steps", [])
    if isinstance(raw_steps, str):
        steps = [s.strip() for s in raw_steps.split("\n") if s.strip()]
    else:
        steps = [str(s).strip() for s in raw_steps if str(s).strip()]

    ans = str(rec.get("answer", rec.get("target", ""))).strip()
    if "####" in ans:
        ans = ans.split("####")[-1].strip()
    ans = ans.rstrip(".")
    if not question or not ans:
        return None

    cands = [str(c).strip() for c in rec.get("candidates", [])] if rec.get("candidates") else extract_prosqa_candidates(question)
    cand_set = {c.lower() for c in cands}
    ans_tok = ans.split()[-1].lower() if ans else ""
    if ans and ans.lower() not in cand_set and ans_tok not in cand_set:
        cands.append(ans)

    prompt = format_prompt(question)
    step_str = " ".join(steps)
    target = f"{step_str}\n#### {ans}" if step_str else f"#### {ans}"
    return ProsQAExample(
        prompt=prompt,
        question=question,
        steps=steps,
        answer=ans,
        target=target,
        candidates=cands,
    )


def load_prosqa_split(
    split: str = "test",
    local_path: Optional[str] = None,
    hf_repo: str = "whynlp/prosqa",
    revision: Optional[str] = None,
) -> List[ProsQAExample]:
    """Load ProsQA from verified local JSON (`data/prosqa/*.json`) or optional HF repo/revision."""
    if local_path is not None:
        p = Path(local_path)
        if p.suffix == ".jsonl":
            rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        else:
            payload = json.loads(p.read_text())
            rows = payload if isinstance(payload, list) else payload.get(split, payload.get("data", []))
    else:
        from datasets import load_dataset

        rows = list(load_dataset(hf_repo, split=split, revision=revision) if revision is not None else load_dataset(hf_repo, split=split))

    out: List[ProsQAExample] = []
    for r in rows:
        ex = parse_prosqa_record(r)
        if ex is not None:
            out.append(ex)
    return out


def _symmetric_tie_hit(values: Sequence[float], cand_lower: Sequence[str], gt_match: str, pick_max: bool) -> float:
    """Award uniform tie-broken credit (1/|tied|) if gt_match attains the extremum."""
    if not values:
        return 0.0
    target = max(values) if pick_max else min(values)
    tied = [cand_lower[i] for i, v in enumerate(values) if v == target]
    return (1.0 / len(tied)) if gt_match in tied else 0.0


def audit_prosqa_shortcuts(examples: Sequence[ProsQAExample]) -> Dict[str, object]:
    """Measure prompt-only heuristic accuracies (both directions) against chance."""
    n = len(examples)
    if n == 0:
        raise ValueError("Cannot audit an empty ProsQA example list")

    chance_sum = 0.0
    first_cand_hits = 0
    second_cand_hits = 0
    freq_hits = 0.0
    min_freq_hits = 0.0
    as_obj_max_hits = 0.0
    as_obj_min_hits = 0.0
    omi_max_hits = 0.0
    omi_min_hits = 0.0
    first_pos_min_hits = 0.0
    first_pos_max_hits = 0.0

    for ex in examples:
        cands = ex.candidates if ex.candidates else [ex.answer]
        chance_sum += 1.0 / max(1, len(cands))
        gt = ex.answer.strip().rstrip(".").lower()
        cand_lower = [c.lower() for c in cands]
        gt_tok = gt.split()[-1] if gt else ""
        gt_match = gt if gt in cand_lower else (gt_tok if gt_tok in cand_lower else gt)

        if cands and cand_lower[0] == gt_match:
            first_cand_hits += 1
        if len(cands) > 1 and cand_lower[1] == gt_match:
            second_cand_hits += 1

        # Compute occurrence, graph-degree, and position cues before the final question sentence
        premise = ex.question.rsplit(".", 1)[0].lower()
        absent_pos = len(premise) + 1
        counts: List[int] = []
        as_obj_counts: List[int] = []
        out_minus_in: List[int] = []
        first_positions: List[int] = []
        for c in cand_lower:
            esc = re.escape(c)
            counts.append(len(re.findall(rf"\b{esc}\b", premise)))
            as_subj = len(re.findall(rf"\bevery\s+{esc}\b", premise))
            as_obj = len(re.findall(rf"\bis\s+(?:an?|the)\s+{esc}\b", premise))
            as_obj_counts.append(as_obj)
            out_minus_in.append(as_subj - as_obj)
            m_pos = re.search(rf"\b{esc}\b", premise)
            first_positions.append(m_pos.start() if m_pos is not None else absent_pos)

        freq_hits += _symmetric_tie_hit(counts, cand_lower, gt_match, pick_max=True)
        min_freq_hits += _symmetric_tie_hit(counts, cand_lower, gt_match, pick_max=False)
        as_obj_max_hits += _symmetric_tie_hit(as_obj_counts, cand_lower, gt_match, pick_max=True)
        as_obj_min_hits += _symmetric_tie_hit(as_obj_counts, cand_lower, gt_match, pick_max=False)
        omi_max_hits += _symmetric_tie_hit(out_minus_in, cand_lower, gt_match, pick_max=True)
        omi_min_hits += _symmetric_tie_hit(out_minus_in, cand_lower, gt_match, pick_max=False)
        first_pos_min_hits += _symmetric_tie_hit(first_positions, cand_lower, gt_match, pick_max=False)
        first_pos_max_hits += _symmetric_tie_hit(first_positions, cand_lower, gt_match, pick_max=True)

    chance = chance_sum / n
    first_acc = first_cand_hits / n
    second_acc = second_cand_hits / n
    freq_acc = freq_hits / n
    min_freq_acc = min_freq_hits / n
    diff_as_obj_max = as_obj_max_hits / n
    diff_as_obj_min = as_obj_min_hits / n
    diff_as_obj_acc = max(diff_as_obj_max, diff_as_obj_min)
    diff_out_minus_in_max = omi_max_hits / n
    diff_out_minus_in_min = omi_min_hits / n
    diff_out_minus_in_acc = max(diff_out_minus_in_max, diff_out_minus_in_min)
    diff_first_min = first_pos_min_hits / n
    diff_first_max = first_pos_max_hits / n
    diff_first_acc = max(diff_first_min, diff_first_max)

    freq_best = max(freq_acc, min_freq_acc)
    max_heuristic = max(
        first_acc,
        second_acc,
        freq_best,
        diff_as_obj_acc,
        diff_out_minus_in_acc,
        diff_first_acc,
    )

    return {
        "n": n,
        "random_chance_floor": chance,
        "first_candidate_acc": first_acc,
        "second_candidate_acc": second_acc,
        "premise_frequency_acc": freq_acc,
        "premise_min_frequency_acc": min_freq_acc,
        "diff_as_obj_max_acc": diff_as_obj_max,
        "diff_as_obj_min_acc": diff_as_obj_min,
        "diff_as_obj": diff_as_obj_acc,
        "diff_out_minus_in_max_acc": diff_out_minus_in_max,
        "diff_out_minus_in_min_acc": diff_out_minus_in_min,
        "diff_out_minus_in": diff_out_minus_in_acc,
        "diff_first_earliest_acc": diff_first_min,
        "diff_first_latest_acc": diff_first_max,
        "diff_first": diff_first_acc,
        "max_prompt_heuristic_acc": max_heuristic,
        "shortcut_gap": max_heuristic - chance,
        "shortcut_free": (max_heuristic - chance) <= 0.05,
    }


def check_split_disjointness(
    splits: Dict[str, Sequence[object]],
    min_train_unique_ratio: float = 0.95,
) -> Dict[str, object]:
    """Compute cross-split normalized-question overlaps and train uniqueness ratio."""
    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    counts = {k: len(v) for k, v in splits.items()}
    sets = {k: {_norm(getattr(e, "question")) for e in v} for k, v in splits.items()}
    unique_counts = {k: len(s) for k, s in sets.items()}
    overlaps: Dict[str, int] = {}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlaps[f"{a}__{b}"] = len(sets[a] & sets[b])
    train_unique_ratio = (
        unique_counts["train"] / counts["train"]
        if "train" in counts and counts["train"] > 0
        else 1.0
    )
    disjoint_ok = all(v == 0 for v in overlaps.values()) and (train_unique_ratio >= min_train_unique_ratio)
    return {
        "counts": counts,
        "unique_counts": unique_counts,
        "overlaps": overlaps,
        "train_unique_ratio": train_unique_ratio,
        "min_train_unique_ratio": min_train_unique_ratio,
        "disjoint_ok": disjoint_ok,
    }


def assert_disjoint_splits(splits: Dict[str, Sequence[object]], min_train_unique_ratio: float = 0.95) -> None:
    """Raise ValueError on cross-split question overlap or suspicious train tiling."""
    report = check_split_disjointness(splits, min_train_unique_ratio=min_train_unique_ratio)
    for pair, ov in report["overlaps"].items():
        if ov > 0:
            a, b = pair.split("__", 1)
            raise ValueError(f"Split leakage detected: {ov} overlapping questions between {a} and {b}")
    if "train" in report["counts"] and report["counts"]["train"] > 0:
        if report["train_unique_ratio"] < min_train_unique_ratio:
            raise ValueError(
                f"Suspicious duplicate rate in train: {report['unique_counts']['train']}/{report['counts']['train']} unique"
            )
