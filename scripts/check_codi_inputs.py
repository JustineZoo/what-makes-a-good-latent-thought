"""Offline GSM8K CODI input comparison. Run as python -m scripts.check_codi_inputs."""

import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from dlm.train import train_codi as trainer
from scripts import current_runs

TRAIN_SHA = "07b2e0180ec74693de60503260c51d86e71931c7569a026f3240939334213609"
TEST_SHA = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
TOKENIZER_SHA = "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4"
IDS_SHA = "7a7a6c65b4f4c4f0d6aaa0b97205a89bfc52f26b2a5bb0fea2f15d316ee9bea2"


def check_train(examples, raw, tokenizer, cfg):
    """Compare the actual local keep set with zhenyi4/codi train.py:263-287."""
    if any(len(raw[k]) != len(examples) for k in ("question", "cot", "answer")):
        raise ValueError("split length mismatch")
    selected = trainer.filter_codi_train_examples(
        examples, tokenizer, max_token_num=cfg["max_token_num"],
        skip_non_digit_answer=cfg["skip_non_digit_answer"],
        use_newline_delims=cfg["use_newline_delims"], historical_prefix=cfg["protocol"] == "v1",
    )
    dataset = trainer.CoLaRQSADataset(examples)
    keep = iter(selected)
    next_kept = next(keep, None)
    digest = hashlib.sha256()
    for i in range(len(examples)):
        q, cot, answer = (raw[k][i] for k in ("question", "cot", "answer"))
        row = dataset[i]
        steps = row["steps"].splitlines()
        target = answer.split(" ")[-1]
        if (q, cot, target) != (row["question"], " ".join(steps), row["answer"]):
            raise ValueError(f"training text differs at row {i}")
        if " ".join(cot.split(" ")[:-1]) != " ".join(steps[:-1]):
            raise ValueError(f"teacher trace differs at row {i}")
        wanted = len(tokenizer.encode(q + cot + answer)) <= 200 and target[0].isdigit()
        if wanted != (next_kept is examples[i]):
            raise ValueError(f"training selection differs at row {i}")
        if wanted:
            digest.update(f"{i}\n".encode())
            next_kept = next(keep, None)
    if next_kept is not None:
        raise ValueError("extra training examples")
    return len(selected), digest.hexdigest()


def check_test(examples, reference, tokenizer):
    changed = []
    for i, (ex, row) in enumerate(zip(examples, reference, strict=True)):
        q = row["question"].strip()
        gold = Decimal(row["answer"].split("####")[-1].strip().replace(",", ""))
        if q != ex.question.strip() or gold != Decimal(ex.answer.replace(",", "")):
            raise ValueError(f"test question or gold differs at row {i}")
        if tokenizer.encode(q.replace("  ", " ")) != tokenizer.encode(q):
            changed.append(i)
    return changed


def main():
    import pyarrow.ipc as ipc
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "arrow-dir", "zen-train", "main-test"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    for path, expected in [(args.zen_train, TRAIN_SHA), (args.main_test, TEST_SHA),
                           (args.tokenizer / "tokenizer.json", TOKENIZER_SHA)]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"unexpected input digest for {path}")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if tok.encode("The answer is: 42") != [128000, 791, 4320, 374, 25, 220, 2983] or tok.eos_token_id != 128009:
        raise ValueError("unexpected BOS, answer, or EOS encoding")
    splits = {}
    for split in ("train", "validation", "test"):
        with ipc.open_stream(str(args.arrow_dir / f"gsm8k-aug-{split}.arrow")) as reader:
            splits[split] = [SimpleNamespace(**row) for batch in reader for row in batch.to_pylist()]
    if list(map(len, splits.values())) != [385620, 500, 1319]:
        raise ValueError("wrong split sizes")
    trainer.assert_disjoint_splits(splits)
    cfg = trainer._resolve_train_defaults(trainer.build_argparser().parse_args(current_runs.train_args("epoch1-0")))
    n, digest = check_train(splits["train"], json.loads(args.zen_train.read_bytes()), tok, cfg)
    changed = check_test(splits["test"], pq.read_table(args.main_test).to_pylist(), tok)
    steps = math.ceil(n / cfg["batch_size"])
    print(json.dumps(dict(kept=n, ordered_ids_sha256=digest, updates_per_epoch=steps,
                          changed_test_prompts=len(changed), first_changed=changed[:5])))
    if (n, digest, steps, len(changed)) != (383820, IDS_SHA, 2999, 336):
        raise ValueError("input comparison changed, review the recipe")


if __name__ == "__main__":
    main()
