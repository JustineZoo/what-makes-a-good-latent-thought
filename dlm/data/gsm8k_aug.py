"""GSM8K-Aug dataset loader and prompt formatter (torch-free at import time)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional


PromptMode = Literal["cot", "no_cot"]

_DEFAULT_HF_REVISIONS: Dict[str, str] = {
    "whynlp/gsm8k-aug": "62440e946e84a628b900b1777447cb06e31cad94",
    "whynlp/gsm8k-aug-nl": "88f8ada36466b03b53bce03937a47ca8f8547f70",
}


@dataclass(frozen=True)
class GSM8KExample:
    question: str
    steps: List[str]
    answer: str
    prompt: str
    target: str


def format_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nSolution:\n"


def format_target(steps: List[str], answer: str, mode: PromptMode = "cot") -> str:
    ans = str(answer).strip()
    if mode == "no_cot":
        return f"#### {ans}"
    if mode == "cot":
        trace = " ".join(s.strip() for s in steps if s.strip())
        return f"{trace}\n#### {ans}" if trace else f"#### {ans}"
    raise ValueError(f"Unknown mode {mode!r}; expected 'cot' or 'no_cot'")


def load_gsm8k_aug_splits(
    dataset_name: str = "whynlp/gsm8k-aug",
    mode: PromptMode = "cot",
    extra_dev_size: int = 0,
    seed: int = 42,
    revision: Optional[str] = None,
) -> Dict[str, List[GSM8KExample]]:
    """Load train, validation, and official test splits from whynlp/gsm8k-aug."""
    from datasets import load_dataset

    rev = revision if revision is not None else _DEFAULT_HF_REVISIONS.get(dataset_name)
    raw = load_dataset(dataset_name, revision=rev) if rev is not None else load_dataset(dataset_name)
    train_ds = raw["train"]
    val_ds = raw["validation"]
    test_ds = raw["test"]

    if extra_dev_size > 0:
        split = train_ds.train_test_split(test_size=extra_dev_size, seed=seed)
        train_ds = split["train"]
        extra_val = split["test"]
    else:
        extra_val = None

    def _convert(ds) -> List[GSM8KExample]:
        out: List[GSM8KExample] = []
        for row in ds:
            q = row["question"]
            steps = list(row["steps"])
            ans = str(row["answer"])
            out.append(
                GSM8KExample(
                    question=q,
                    steps=steps,
                    answer=ans,
                    prompt=format_prompt(q),
                    target=format_target(steps, ans, mode=mode),
                )
            )
        return out

    val_examples = _convert(val_ds)
    if extra_val is not None:
        val_examples.extend(_convert(extra_val))

    return {
        "train": _convert(train_ds),
        "validation": val_examples,
        "test": _convert(test_ds),
    }


def load_gsm8k_nl_splits(
    dataset_name: str = "whynlp/gsm8k-aug-nl",
    local_dir: Optional[str] = None,
    mode: PromptMode = "cot",
    seed: int = 42,
    revision: Optional[str] = None,
) -> Dict[str, List[GSM8KExample]]:
    """Load untemplated GSM8K-Aug-NL splits from HF (`whynlp/gsm8k-aug-nl`) or `gsm8k-nl.py` JSON."""
    if local_dir is None:
        return load_gsm8k_aug_splits(
            dataset_name=dataset_name,
            mode=mode,
            extra_dev_size=0,
            seed=seed,
            revision=revision,
        )

    import json
    from pathlib import Path

    root = Path(local_dir)
    out: Dict[str, List[GSM8KExample]] = {}
    for split_key, fname in [("train", "train.json"), ("validation", "val.json"), ("test", "test.json")]:
        p = root / fname
        rows = json.loads(p.read_text()) if p.exists() else []
        exs: List[GSM8KExample] = []
        for row in rows:
            q = str(row["question"]).strip()
            raw_steps = row.get("steps", [])
            steps = [str(s) for s in raw_steps] if isinstance(raw_steps, list) else [str(raw_steps)]
            ans = str(row["answer"]).strip()
            exs.append(
                GSM8KExample(
                    question=q,
                    steps=steps,
                    answer=ans,
                    prompt=format_prompt(q),
                    target=format_target(steps, ans, mode=mode),
                )
            )
        out[split_key] = exs
    return out
