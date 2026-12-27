"""Phase 2d: Out-of-distribution final-answer math loaders (SVAMP, GSM-Hard, MultiArith, GSM-Symbolic)."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dlm.data.gsm8k_aug import GSM8KExample, format_prompt
from dlm.eval.gsm8k_metrics import _FINAL_HASH_RE, parse_decimal

OOD_MATH_DATASETS: Tuple[str, ...] = ("svamp", "gsm_hard", "multiarith", "gsm_symbolic")

_DATASET_SPECS: Dict[str, Tuple[str, str]] = {
    "svamp": ("ChilleD/SVAMP", "test"),
    "gsm_hard": ("reasoning-machines/gsm-hard", "train"),
    "multiarith": ("ChilleD/MultiArith", "test"),
    "gsm_symbolic": ("apple/GSM-Symbolic", "test"),
}

_DATASET_CONFIGS: Dict[str, str] = {
    "gsm_symbolic": "main",
}

_DEFAULT_HF_REVISIONS: Dict[str, str] = {
    "svamp": "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef",
    "gsm_hard": "960448f73503112d4226baeb8eb41d3fb5ae2506",
    "multiarith": "144d44c3fb87c0b9097ac9593c789e716a282e3e",
    "gsm_symbolic": "93b5b3758d9d9841ffe81d6cd2ae2b030685b078",
}

DEFAULT_GSM_SYMBOLIC_LOCAL_PATH = Path("data/gsm_symbolic/main/test.jsonl")


def _clean_numeric_answer(raw: object) -> str:
    if isinstance(raw, bool):
        return str(raw)
    s = str(raw).strip().replace(",", "").replace("$", "")
    if not s:
        return ""
    try:
        d = Decimal(s)
    except InvalidOperation:
        return s
    if not d.is_finite() or (d != 0 and abs(d.adjusted()) > 200):
        return s
    out = format(d, "f")
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    if out in ("", "-0"):
        return "0"
    return out


def _normalize_record(rec: Dict[str, object], dataset_name: str) -> Optional[GSM8KExample]:
    if dataset_name == "svamp":
        body = str(rec.get("Body", "")).strip()
        q_part = str(rec.get("Question", rec.get("question", ""))).strip()
        question = f"{body} {q_part}".strip() if body and body not in q_part else q_part
        ans = _clean_numeric_answer(rec.get("Answer", rec.get("answer", "")))
    elif dataset_name == "gsm_hard":
        question = str(rec.get("input", rec.get("question", ""))).strip()
        ans = _clean_numeric_answer(rec.get("target", rec.get("answer", "")))
    elif dataset_name == "multiarith":
        question = str(rec.get("question", rec.get("sQuestion", ""))).strip()
        raw_ans = rec.get("final_ans", rec.get("answer", rec.get("lSolutions", "")))
        if isinstance(raw_ans, list):
            raw_ans = raw_ans[0] if raw_ans else ""
        ans = _clean_numeric_answer(raw_ans)
    elif dataset_name == "gsm_symbolic":
        question = str(rec.get("question", "")).strip()
        raw_ans = rec.get("answer", "")
        ans_str = str(raw_ans).strip()
        if not ans_str:
            ans = ""
        else:
            matches = _FINAL_HASH_RE.findall(ans_str)
            if matches:
                ans = _clean_numeric_answer(matches[-1])
            elif parse_decimal(ans_str) is not None:
                ans = _clean_numeric_answer(ans_str)
            else:
                raise ValueError(f"Malformed GSM-Symbolic answer without final '#### <num>': {raw_ans!r}")
    else:
        raise ValueError(f"Unsupported OOD math dataset: {dataset_name!r}")

    if not question or not ans:
        return None
    prompt = format_prompt(question)
    target = f"#### {ans}"
    return GSM8KExample(
        prompt=prompt,
        question=question,
        steps=[],
        answer=ans,
        target=target,
    )


def _read_ood_rows(
    key: str,
    local_path: Optional[str] = None,
    revision: Optional[str] = None,
) -> List[Dict[str, object]]:
    if local_path is not None:
        p = Path(local_path)
        if p.suffix == ".jsonl":
            return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        payload = json.loads(p.read_text())
        return payload if isinstance(payload, list) else payload.get("data", [])

    from datasets import load_dataset

    hf_id, split = _DATASET_SPECS[key]
    rev = revision if revision is not None else _DEFAULT_HF_REVISIONS.get(key)
    cfg_name = _DATASET_CONFIGS.get(key)
    kwargs: Dict[str, object] = {"split": split}
    if cfg_name is not None:
        kwargs["name"] = cfg_name
    if rev is not None:
        kwargs["revision"] = rev
    return list(load_dataset(hf_id, **kwargs))


def load_ood_math_split(
    name: str,
    local_path: Optional[str] = None,
    max_examples: Optional[int] = None,
    revision: Optional[str] = None,
) -> List[GSM8KExample]:
    """Load SVAMP, GSM-Hard, MultiArith, or GSM-Symbolic into GSM8KExample format."""
    key = name.lower().replace("-", "_")
    if key not in _DATASET_SPECS:
        raise ValueError(f"Unknown OOD dataset {name!r}; expected one of {list(_DATASET_SPECS)}")

    rows = _read_ood_rows(key, local_path=local_path, revision=revision)
    examples: List[GSM8KExample] = []
    for rec in rows:
        ex = _normalize_record(rec, key)
        if ex is not None:
            examples.append(ex)
            if max_examples is not None and len(examples) >= max_examples:
                break
    return examples


def load_ood_math_split_with_meta(
    name: str,
    local_path: Optional[str] = None,
    max_examples: Optional[int] = None,
    revision: Optional[str] = None,
) -> Tuple[List[GSM8KExample], List[Dict[str, object]]]:
    """Load an OOD math split along with per-row provenance metadata (aligned 1-to-1)."""
    key = name.lower().replace("-", "_")
    if key not in _DATASET_SPECS:
        raise ValueError(f"Unknown OOD dataset {name!r}; expected one of {list(_DATASET_SPECS)}")

    rows = _read_ood_rows(key, local_path=local_path, revision=revision)
    examples: List[GSM8KExample] = []
    meta_rows: List[Dict[str, object]] = []
    for orig_idx, rec in enumerate(rows):
        ex = _normalize_record(rec, key)
        if ex is not None:
            examples.append(ex)
            meta_rows.append(
                {
                    "orig_idx": orig_idx,
                    "id": rec.get("id"),
                    "original_id": rec.get("original_id"),
                    "instance": rec.get("instance"),
                    "canary": rec.get("canary"),
                }
            )
            if max_examples is not None and len(examples) >= max_examples:
                break
    return examples, meta_rows


def load_optional_gsm_symbolic(
    local_path: Optional[str] = None,
    max_examples: Optional[int] = None,
    revision: Optional[str] = None,
) -> List[GSM8KExample]:
    """Load GSM-Symbolic (main) from explicit path, default local path, or pinned HF repo."""
    resolved = local_path
    if resolved is None and DEFAULT_GSM_SYMBOLIC_LOCAL_PATH.exists():
        resolved = str(DEFAULT_GSM_SYMBOLIC_LOCAL_PATH)
    return load_ood_math_split(
        "gsm_symbolic",
        local_path=resolved,
        max_examples=max_examples,
        revision=revision,
    )
