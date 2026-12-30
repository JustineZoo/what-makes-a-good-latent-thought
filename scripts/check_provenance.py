"""Offline checks for split identity, printed selection history and historical error labels."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess

from scripts import check_m3_budgets as budgets, current_runs as run, review_metrics as metrics
from scripts import regrade_records as grade
from scripts.current_runs import require

RECORD = Path("configs/offline_provenance.json")
COCONUT = "27273cb8cca4bb763c041a63b036d0c3b7cbbb48"
PRONTO = "f0145b867b3c106285ec9ea1941a3f6eb7c6162d"
ABORTS = ("1099383", "1099402", "1099407", "1099415")


def source():
    return metrics.source_pin(["scripts/check_provenance.py", budgets.RECORD, "configs/recorded_predictions.json",
        "configs/offline_review.json", "dlm/data/gsm8k_aug.py", "dlm/data/ood_math.py",
        "dlm/data/prontoqa_nl.py", "dlm/data/prosqa.py", "dlm/eval/colar_probe.py",
        "dlm/eval/gsm8k_metrics.py", "scripts/regrade_records.py", "scripts/check_m3_budgets.py",
        "run_m3_12ep_gated.sbatch", "scripts/review_metrics.py", "configs/probe_evidence.json",
        "configs/frozen_inputs.sha256"])


def key(question):
    return " ".join(question.casefold().split())


def inventory(pairs):
    seen, conflicting = {}, []
    for i, (q, a) in enumerate(pairs):
        k = key(q)
        j, first = seen.setdefault(k, (i, a))
        if first != a:
            conflicting.append([j, first, i, a])
    return dict(rows=len(pairs), unique=len(seen), conflicts=conflicting)


def compare(a, b):
    """Keep original indices. Require unique questions on both sides."""
    def index(rows):
        result = {key(q): (i, grade.parse_decimal(v)) for i, (q, v) in enumerate(rows)}
        require(all(v is not None for _, v in result.values()), "invalid gold")
        require(len(result) == len(rows), "ambiguous question keys")
        return result
    x, y = index(a), index(b)
    shared = x.keys() & y.keys()
    return dict(shared=len(shared), conflicts=sorted([[x[k][0], str(x[k][1]), y[k][0], str(y[k][1])]
                for k in shared if x[k][1] != y[k][1]]))


def fraction_probe(steps, trials, tokenizer):
    import tokenizers
    from dlm.eval.gsm8k_metrics import score_prediction
    pins = dict(line.split("  ")[::-1] for line in Path("configs/frozen_inputs.sha256").read_text().splitlines())
    require(run.sha_file(tokenizer) == pins["colar/models/llms/Llama-3.2-1B-Instruct/tokenizer.json"],
            "wrong tokenizer")
    tok = tokenizers.Tokenizer.from_file(str(tokenizer))
    gold = "\n".join(steps)
    gold_hash = metrics.digest(tok.encode(gold, add_special_tokens=False).ids)
    widths = run.read(Path("configs/probe_evidence.json"))["widths"]
    exact = []
    for c, record in widths.items():
        rows = run.read(trials / f"f{c}.json")["rows"]
        require(metrics.digest(rows) == record["paired_sha256"], "different CPU predictions")
        row = rows[313]
        if row["solo_hash"] == gold_hash:
            require(row["solo"] == score_prediction(gold, steps, "15").step_exact_acc, "changed scoring")
            exact.append(int(c))
    return dict(official_index=319, nonempty_index=313, exact_token_factors=exact,
                gold_score=score_prediction(gold, steps, "15").step_exact_acc)


def math_data(cache, trials, tokenizer):
    import pyarrow as pa
    from dlm.data import gsm8k_aug as gsm, ood_math as ood
    from dlm.eval.colar_probe import has_trailing_junk
    from dlm.eval.gsm8k_metrics import parse_decimal, compute_step_decodability, extract_steps
    hashes, counts, evaluation = {}, {}, {}

    def read(dataset, revision, split):
        folder = cache / dataset / "default" / "0.0.0" / revision
        path, = folder.glob(f"*-{split}.arrow")
        hashes[str(path.relative_to(cache))] = run.sha_file(path)
        return pa.ipc.open_stream(str(path)).read_all()

    differences, coverage = {}, {}
    for split in ("validation", "test", "train"):
        original, nl = [read("whynlp___" + name, gsm._DEFAULT_HF_REVISIONS["whynlp/" + name], split)
                        for name in ("gsm8k-aug", "gsm8k-aug-nl")]
        require(original["answer"] == nl["answer"], "changed NL gold order")
        questions = original["question"].to_pylist()
        answers = original["answer"].to_pylist()
        alternative = nl["question"].to_pylist()
        changed = [i for i, (a, b) in enumerate(zip(questions, alternative, strict=True)) if a != b]
        require(all("".join(questions[i].split()) == "".join(alternative[i].split()) for i in changed),
                "substantive NL question change")
        differences[split] = changed
        pairs = list(zip(questions, answers))
        counts[split] = inventory(pairs)
        nonempty = matched = unreadable = 0
        for steps in original["steps"].to_pylist():
            nonempty += sum(bool(step.strip()) for step in steps)
            parsed = extract_steps(steps)
            matched += len(parsed)
            unreadable += sum(value is None for _, _, value in parsed)
        coverage[split] = dict(nonempty=nonempty, matched=matched, unreadable=unreadable)
        if split == "train":
            train = {key(q) for q in questions} | {key(q) for q in alternative}
            counts["nl_train"] = inventory(list(zip(alternative, answers)))
        else:
            evaluation[split] = pairs
            if split == "test":
                controls = Counter()
                steps = original["steps"][319].as_py()
                require(steps[1] == "<<3/4=3/4>>" and answers[319] == "15" and
                        sum(any(x.strip() for x in s) for s in original["steps"][:319].to_pylist()) == 313,
                        "changed fraction example")
                fraction = fraction_probe(steps, trials, tokenizer)
                for steps in original["steps"].to_pylist():
                    steps = [step for step in steps if step.strip()]
                    if not steps:
                        controls["empty"] += 1
                        continue
                    text = " ".join(steps)
                    result = compute_step_decodability(text, steps)
                    controls["flagged"] += int(has_trailing_junk(text, steps))
                    controls["steps"] += result["n_gold_steps"]
                    controls["valid"] += result["valid_pred_steps"]
    for name, dataset in (("svamp", "ChilleD___svamp"), ("multiarith", "ChilleD___multi_arith"),
                          ("gsm_hard", "reasoning-machines___gsm-hard")):
        rows = read(dataset, ood._DEFAULT_HF_REVISIONS[name], ood._DATASET_SPECS[name][1]).to_pylist()
        if name == "gsm_hard":
            upstream = read("juyoung-trl___gsm-hard", "fb5ed446258f12c5e46cb27de4a00fd4934ee1b5", "train")
            require(all(r["input"] == u["instruction"] and str(r["target"]) == str(u["response"])
                        for r, u in zip(rows, upstream.to_pylist(), strict=True)), "GSM-Hard source drift")
        records = [ood._normalize_record(r, name) for r in rows]
        require(all(x and parse_decimal(x.answer) is not None for x in records), "missing OOD target")
        if name == "svamp":
            require([r["question_concat"] for r in rows] == [x.question for x in records], "SVAMP prompt drift")
        pairs = [(x.question, x.answer) for x in records]
        evaluation[name] = pairs
        counts[name] = inventory(pairs)
    overlaps = {}
    for split, pairs in evaluation.items():
        require(grade.pair_digest(pairs) == grade.ORDER[split], f"wrong split {split}")
        keys = {key(q) for q, _ in pairs}
        overlaps[split] = len(train & keys)
        require(not overlaps[split], f"GSM8K training overlap with {split}")
        if split != "validation":
            require(keys.isdisjoint(key(q) for q, _ in evaluation["validation"]), "validation overlap")
    return dict(files=hashes, counts=counts, train_overlap=overlaps, nl_changed=differences, gold_controls=controls,
                coverage=coverage, fraction=fraction,
                shared=compare(evaluation["test"], evaluation["gsm_hard"]))


def conflict_scores(root, conflict):
    test, gold, hard, other = conflict
    result = {}
    for path, record in run.read(grade.RECORDS).items():
        if record["split"] not in ("test", "gsm_hard"):
            continue
        file = root / "outputs" / path
        require(run.sha_file(file) == record["sha256"], f"changed predictions {path}")
        idx, original, alternative = (test, gold, other) if record["split"] == "test" else (hard, other, gold)
        row = json.loads(file.read_bytes().splitlines()[idx])
        require(row["idx"] == idx and Decimal(str(row["gold"])) == Decimal(original), "conflicting gold index")
        latent = not record["run"].startswith(("m3_cot_", "m3_nocot_"))
        before, after = [grade.grade(dict(row, gold=g), latent, record["strict"])[1]
                         for g in (original, alternative)]
        out = result.setdefault(record["split"], dict(files=0, original_hits=[], alternative_hits=[]))
        out["files"] += 1
        if before:
            out["original_hits"].append(record["run"])
        if after:
            out["alternative_hits"].append(record["run"])
    return result


def git_blob(repo, sha, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{sha}:{path}"])


def logic_data(root, upstream, generated):
    from dlm.data.prontoqa_nl import parse_prontoqa_nl_record
    from dlm.eval.colar_probe import has_trailing_junk
    from dlm.eval.gsm8k_metrics import compute_step_decodability
    sources, raw, noise = {}, [], {}
    for name in ("run_experiment.py", "proof.py", "theory.py", "fol.py", "syntax.py", "prompt.py", "bad_patterns.txt"):
        require(git_blob(upstream / "prontoqa", PRONTO, name) == (generated / name).read_bytes(),
                f"generation source mismatch {name}")
    for seed in (101, 102, 103, 104):
        f = generated / f"5hop_0shot_random_seed{seed}.json"
        sources[f.name] = run.sha_file(f)
        data = run.read(f)
        require(len(data) == 2600, "short generator shard")
        for i, item in enumerate(data.values(), 1):
            require(data[f"example{i}"] == item, "reordered generator output")
            x = item["test_example"]
            chain = x["chain_of_thought"]
            require(len(chain) == 11, "unexpected proof length")
            raw.append(dict(question=x["question"]+" "+x["query"], answer=x["answer"],
                            steps=[" ".join(chain[j:j+2]) for j in range(0, len(chain), 2)]))
            require(parse_prontoqa_nl_record(item) == parse_prontoqa_nl_record(raw[-1]), "ProntoQA loader drift")
    require(len({key(x["question"]) for x in raw}) == len(raw), "duplicate generation")
    pins = run.read(Path("configs/offline_review.json"))["evidence"]["datasets"]
    for split, lo, hi in (("train", 0, 9000), ("valid", 9000, 9200), ("test", 9200, 10000)):
        for ds in ("prontoqa", "prosqa"):
            f = root / "data" / ds / f"{ds}_{split}.json"
            require(run.sha_file(f) == pins[ds]["files"][split], f"{ds} data drift")
            if ds == "prosqa":
                require(git_blob(upstream / "coconut", COCONUT, "data/"+f.name) == f.read_bytes(), "ProsQA drift")
            else:
                require(run.read(f) == raw[lo:hi], "different ProntoQA generation or split")
            if split == "test":
                rows = run.read(f)
                counts = Counter()
                for row in rows:
                    steps = row["steps"]
                    text = " ".join(steps)
                    score = compute_step_decodability(text, steps)
                    counts["rows"] += 1
                    counts["flagged"] += int(has_trailing_junk(text, steps))
                    counts["sentences"] += score["n_gold_steps"]
                    counts["valid"] += score["valid_pred_steps"]
                noise[ds] = dict(counts)
    return dict(coconut=COCONUT, prontoqa=PRONTO, shards=sources, gold_controls=noise)


def validation(out, history, *, logic, adapter):
    epochs, dev, test, windows = (15, 200, 800, 36) if logic else (10, 500, 1319, 1507)
    tests = list(re.finditer(r"^(?:Official Test|(?:ProntoQA|GSM8K) Test) .*", out, re.M))
    require(len(tests) == 1, "missing or multiple test summaries")
    before = out[:tests[0].start()]
    require("best" not in out.lower(), "review checkpoint selection")
    if adapter:
        require(tests[0][0].startswith(f"Official Test (n={test})") and
                before.count("saved final adapter") == before.count(f"Validation (n={dev})") == 1 and
                before.index("saved final adapter") < before.index(f"Validation (n={dev})"),
                "adapter evaluation order")
        return []
    require(tests[0][0].startswith("ProntoQA " if logic else "GSM8K "), "wrong task")
    vals = re.findall(r"\[epoch (\d+)\] Val(?:idation)? \(n=(\d+)\): (?:E2E Ans|Ans Acc)=([.\d]+)%", before)
    require([(int(i), int(n)) for i, n, _ in vals] == [(i, dev) for i in range(1, epochs+1)],
            "missing validation or early test")
    if history is not None:
        require(len(history) == epochs, "short epoch history")
        for i, (row, (_, _, rate)) in enumerate(zip(history, vals), 1):
            require(row["epoch"] == i and row["step"] == i * windows and
                    f"{100*row['val_answer_accuracy']:.2f}" == rate, "validation history mismatch")
    return [int(Decimal(rate)*100) for _, _, rate in vals]


def selection(root):
    chains = run.read(budgets.RECORD)["chains"]
    files, gates, curves, earlier = {}, {}, {}, []
    histories = 0

    def stdout(job):
        path, = (root / "logs").glob(f"*_{job}.out")
        files[path.name] = run.sha_file(path)
        return path.read_text()

    for task, family, d, _ in budgets.paths():
        parts = []
        for job in chains[d.name]:
            text = stdout(job)
            if task.startswith("gsm8k"):
                margin, = re.findall(r"Margin vs strongest CoLaR = \+([.\d]+) pts \(threshold \+7.50 pts\)", text)
                require("PASS: Proceeding with M3 10-epoch run." in text, "missing progression banner")
                gates.setdefault(margin, []).append(job)
            parts.append(text)
        history = None
        if family.startswith("colar") or family == "mtp_c5":
            p = d / "epoch_history.json"
            files[str(p)] = run.sha_file(root / p)
            history = run.read(root / p)
            histories += len(history)
        vals = validation("\n".join(parts), history, logic=task.startswith("prontoqa"),
                          adapter=family in budgets.ADAPTERS)
        if vals:
            curves[d.name] = vals
            if max(vals) > vals[-1]:
                earlier.append(d.name)
    for job in ABORTS:
        text = stdout(job)
        require("+7.96 pts (threshold +8.00 pts)" in text and "FAIL: Margin" in text
                and " update " not in text, "unexpected aborted gate")
    return dict(files=metrics.digest(files), histories=histories, aborted=list(ABORTS), gates=gates,
                logged_epochs=sum(map(len, curves.values())), validation_digest=metrics.digest(curves),
                earlier_higher=earlier)


def error_labels(root, ds):
    n = {"prontoqa": 800, "prosqa": 500}[ds]
    files, flagged, correct = {}, [], 0
    for task, family, d, _ in budgets.paths():
        if not task.startswith("prontoqa") or family == "cot":
            continue
        adapter = family == "nocot"
        if ds == "prosqa":
            d = d.with_name(d.name.replace("prontoqa_v2", "prosqa"))
        path = d / ("metrics.json" if adapter else f"metrics_{ds}.json")
        files[str(path)] = run.sha_file(root / path)
        row = run.read(root / path)
        if adapter:
            row = row["test"]
        require(row["n"] == n and row["error_type_counts"]["malformed_step"] == n,
                f"recheck historical error labels {path}")
        hits = row["answer_accuracy"] * row["n"]
        require(0 < hits <= n and abs(hits-round(hits)) < 1e-8, "invalid answer count")
        correct += round(hits)
        flagged.append(d.name)
    return dict(files=metrics.digest(files), all_malformed=flagged, correct=correct)


def collect(root, training, cache, upstream, generated, trials, tokenizer):
    budgets.check(training, read_steps=False)
    math = math_data(cache, trials, tokenizer)
    conflict, = math["shared"]["conflicts"]
    return dict(source=source(), math=math, sensitivity=conflict_scores(root, conflict),
                logic=logic_data(root, upstream, generated), selection=selection(training),
                labels={ds: error_labels(root, ds) for ds in ("prontoqa", "prosqa")})


def check_host(root):
    data = run.read(RECORD)
    require(selection(root) == data["selection"] and
            all(error_labels(root, ds) == data["labels"][ds] for ds in ("prontoqa", "prosqa")),
            "changed selection or error metadata")
    conflict, = data["math"]["shared"]["conflicts"]
    require(conflict_scores(root, conflict) == data["sensitivity"], "changed label sensitivity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "training", "cache", "upstream", "generated", "trials", "tokenizer"):
        parser.add_argument("--" + name, type=Path, required=True)
    require(collect(**vars(parser.parse_args())) == run.read(RECORD), "offline provenance drift")
    print("Offline provenance matched. Execution and historical source identity remain unverified.")
