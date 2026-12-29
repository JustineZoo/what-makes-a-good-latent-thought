"""Recompute saved answer decisions from prediction text, independently of logged flags."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from dlm.eval.gsm8k_metrics import decimals_equal, extract_final_answer, extract_final_answer_text, parse_decimal

ORDER = {'gsm_hard': '4655fbba1e43b056749914a32b6f5877c293654b24bfb65fa405594e1ef4fc6d',
         'test': 'd6224df4edf8fd519f8788ca0fefb05b9a12d2f261b755ab58ec87e14c690ff2',
         'validation': '235add1926fb0cf256de69d1892ba5df2127b63cbf2d1ba2b0d1427dffe3d4ce',
         'multiarith': '3c2a4396437d437525faad58415c562e68ff120d7d74c4480839bb372f60f585',
         'svamp': 'd46842b40a8b133a013a527657e37d4dc907806ed26f03c31737cb29ee196d77',
         'gsm8k_intervention': 'b54bd3f025cf38ee236d74b6887d2777cc95c214600b6184a49318642247fd6f',
         'prosqa_intervention': '6270fdd62c7056706ff4f2cc9547e5cbd4619ef6651e021213d9a84bc44714b4',
         'symbolic': 'da4e7085b35d81502503fbf1371d9f9744a6406150344facabb6e9f247201dc9'}
SIZES = dict(test=1319, validation=500, gsm_hard=1319, svamp=300, multiarith=180, symbolic=5000)
BASE = "audit_rescores_20261225"
COT = "cot_rescore_fixed_regex"
DIRECT = "audit_rescores_v100_20261227/nocot_ood"
SYMBOLIC = "gsm_symbolic_eval/gsm_symbolic_merged_m3_sched.json"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def field(text):
    """The latent generators return a decoded answer with an optional Answer: delimiter."""
    answer = text.strip().strip("#").strip()
    for delimiter in ("Answer:", "####"):
        if delimiter in answer:
            return answer.rsplit(delimiter, 1)[1].strip()
    return answer


def grade(row, latent, strict):
    gold = parse_decimal(row["gold"])
    require(gold is not None, "bad gold")
    text = row.get("pred_text", row.get("raw_pred"))
    require(isinstance(text, str), "missing original prediction")
    literal = field(text) if latent else extract_final_answer_text(text)
    pred = parse_decimal(literal)
    if strict:
        return pred is not None, pred == gold
    if latent:
        pred = parse_decimal(extract_final_answer_text("#### " + literal))
    return pred is not None, decimals_equal(pred, gold)


def pair_digest(pairs):
    digest = hashlib.sha256()
    for pair in pairs:
        digest.update((json.dumps(pair) + "\n").encode())
    return digest.hexdigest()


def regrade(path, n, accuracy, latent, strict=False, expected_parsed=None):
    raw = path.read_bytes()
    pairs, flips = [], []
    saved = current = parsed = old_count = 0
    for i, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        require(type(row["idx"]) is int and row["idx"] == i and row["question"], f"{path} index {i}")
        pairs.append((row["question"], str(row["gold"])))
        ok, correct = grade(row, latent, strict)
        flag = row["exact_decimal_match" if strict else "answer_correct"]
        require(type(flag) is bool or (strict and flag is None), f"bad correctness flag {path}:{i}")
        old_count += int(flag is not None)
        parsed += int(ok)
        current += int(correct)
        saved += int(bool(flag))
        if correct != bool(flag):
            flips.append(i)
    if strict:
        require(old_count == expected_parsed, "wrong saved exact parse count")
    require(len(pairs) == n and saved/n == accuracy, f"wrong saved numerator or denominator {path} {saved}/{len(pairs)} vs {accuracy}")
    return dict(n=n, saved=saved, correct=current, parsed=parsed, old_parsed=expected_parsed,
                flips=flips, examples=pair_digest(pairs), sha256=hashlib.sha256(raw).hexdigest())



ARMS = ("baseline", "k0_strip", "all_mean_lat_val_natural", "all_mean_lat_val_matched",
        "all_mean_lat_train1k_natural", "all_mean_lat_train1k_matched", "all_zero_natural", "all_zero_matched")


def interventions(outputs):
    from dlm.eval.gsm8k_metrics import score_prediction
    results, gold = {}, {}
    for key in ("gsm8k_route_b", "gsm8k_colar_ca", "gsm8k_colar_c5", "prosqa_route_b", "prosqa_colar_ca"):
        ds, model = key.split("_", 1)
        n = 1319 if ds == "gsm8k" else 500
        for seed in range(3):
            prefix = f"causal_audit/redundancy_step2/all_slot/{key}_s{seed}_"
            meta = json.loads((outputs / (prefix + "meta.json")).read_text())["summary"]
            for arm in ARMS:
                path = prefix + arm + ".jsonl"
                raw = (outputs / path).read_bytes()
                rows = [json.loads(line) for line in raw.splitlines()]
                if arm == "baseline":
                    base = rows
                require(len(rows) == n == meta[arm]["n"], f"short arm {path}")
                saved = correct = 0
                flips = []
                for i, (row, ref) in enumerate(zip(rows, base)):
                    require((row["idx"], row["seed"], row["dataset"], row["model"], row["condition"]) ==
                            (i, seed, ds, model, arm), f"wrong intervention {path} {i}")
                    require(row["base_ans"] == ref["pred_ans"] and row["base_correct"] is ref["correct"]
                            and type(row["correct"]) is bool and row["gold_ans"] == ref["gold_ans"],
                            f"wrong pairing {path} {i}")
                    literal = row["pred_raw"]
                    if ds == "gsm8k":
                        # Match canonical_pred_str in the original redundancy evaluator.
                        number = extract_final_answer(literal)
                        answer = "" if number is None else (
                            str(round(number)) if abs(number-round(number)) < 1e-6 else f"{number:.8g}")
                    else:
                        answer = field(literal.rsplit("The answer is:", 1)[-1])
                    ok = score_prediction("#### " + answer, [], row["gold_ans"], answer_only=True).answer_correct
                    saved += int(row["correct"])
                    correct += int(ok)
                    if ok != row["correct"]:
                        flips.append(i)
                order = pair_digest([r["gold_ans"] for r in rows])
                require(gold.setdefault(ds, order) == order, f"changed gold order {path}")
                require(saved/n == meta[arm]["acc"], f"incorrect summary {path}")
                results[path] = dict(run=f"{key}_s{seed}", split=ds + "_intervention", n=n,
                                     saved=saved, correct=correct, flips=flips, examples=order,
                                     sha256=hashlib.sha256(raw).hexdigest())
    return results


def build(outputs=Path("outputs")):
    def read(path):
        return json.loads((outputs / path).read_text())

    results = {}
    def add(run, split, path, accuracy, *, strict=False, parsed=None):
        latent = not run.startswith(("m3_cot_", "m3_nocot_"))
        result = regrade(outputs / path, SIZES[split], accuracy, latent, strict, parsed)
        require(path not in results, "duplicate prediction input")
        results[path] = dict(run=run, split=split, strict=strict, **result)

    for row in read(f"{BASE}/gsm_hard_summary.json")["runs"]:
        run, m = row["name"], row["metrics"]
        add(run, "gsm_hard", f"{BASE}/gsm_hard/{run}/preds_gsm_hard.jsonl",
            m["exact_decimal_accuracy"], strict=True, parsed=m["exact_decimal_parsed"])
    for run, row in read(f"{COT}/summary.json")["runs"].items():
        for split in ("validation", "test", "svamp", "multiarith"):
            id_split = split in ("validation", "test")
            m = row[split] if id_split else row["ood"][split]
            suffix = split if id_split else "ood_" + split
            add(run, split, f"{COT}/{run}/preds_{suffix}.jsonl", m["answer_accuracy"])
    for row in read(f"{BASE}/nocot_id_summary.json")["runs"]:
        for split in ("validation", "test"):
            add(row["run_name"], split, f"{BASE}/nocot_s{row['seed']}/preds_{split}.jsonl",
                row[split]["metrics"]["answer_accuracy"])
    for run, record in read("audit_rescores_v100_20261227/nocot_svamp_multiarith_summary.json")["runs"].items():
        for split in ("svamp", "multiarith"):
            add(run, split, f"{DIRECT}/{run}/preds_{split}.jsonl", record["splits"][split]["metrics"]["answer_accuracy"])
    for run, row in read(SYMBOLIC)["runs"].items():
        if run.startswith("m3_") and "codi" not in run and "_10ep_s" in run:
            p = Path(row["preds_path"]).relative_to("outputs")
            require(".." not in p.parts and p.parent.name == run, "wrong symbolic prediction path")
            add(run, "symbolic", str(p), row["acc"], parsed=row["parsed"])
    results.update(interventions(outputs))
    for path, record in results.items():
        require(record["examples"] == ORDER[record["split"]], f"wrong split or order {path}")
    return results


def describe(results):
    stats = defaultdict(lambda: [0]*5)
    for row in results.values():
        s = stats[row["split"]]
        s[0] += 1
        s[1] += row["n"]
        s[2] += len(row["flips"])
        s[3] += row["saved"]
        s[4] += row["correct"]
    return dict(stats)


def check_cascade(data):
    pairs = data["per_example"]
    from dlm.eval.gsm8k_metrics import score_prediction
    for seed in ("s0", "s1", "s2"):
        rb, cot = pairs["route_b"][seed], pairs["cot_sft"][seed]
        require(len(rb) == len(cot) == 1319 and
                pair_digest((r["question"], r["gold"]) for r in rb) == ORDER["test"], "wrong cascade split")
        accepted = success = fallback = 0
        for i, (r, c) in enumerate(zip(rb, cot)):
            require((i, r["question"], r["gold"]) == (c["idx"], c["question"], c["gold"]) and i == r["idx"],
                    "misaligned cascade")
            for row, text in ((r, "#### " + str(r["pred"])), (c, c["pred_text"])):
                require(score_prediction(text, [], row["gold"], answer_only=True).answer_correct is row["correct"],
                        f"changed fallback decision {seed} {i}")
            keep = r["n_decoded_steps"] > 0 and r["n_valid_steps"] == r["n_decoded_steps"]
            require(r["accepted_eq100"] is keep, "wrong switch")
            accepted += int(keep)
            success += int(r["correct"] if keep else c["correct"])
            fallback += int(c["correct"])
        summary = data["statistics"]["same_seed_paired"]["valid_frac_eq_1.00"]["per_seed"][seed]
        require(accepted == summary["n_accepted"] and abs(success/1319-summary["empirical_cascade_acc"]) < 1e-10
                and fallback/1319 == summary["cot_acc_all"], "wrong cascade results")


if __name__ == "__main__":
    import sys
    data = build(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as fp:
        json.dump(data, fp, sort_keys=True, indent=2)
    print(describe(data))


RECORDS = Path("configs/recorded_predictions.json")


def reviewed(disk=False):
    rows = json.loads(RECORDS.read_text())
    require(len(rows) == 225 and sum(v["n"] for v in rows.values()) == 316902, "missing prediction rows")
    if disk:
        require(rows == build(), "changed regrade, saved flags, or raw predictions")
    return rows


def describe_review():
    records = reviewed()
    lines = ["### Saved prediction checks", "",
             "The [per-file record](configs/recorded_predictions.json) gives hashes, previous and current "
             "counts and zero-based changed indices. The disk check reruns [the grader](scripts/regrade_records.py) "
             "on the prediction strings. Counts include repeated questions across seeds and arms. "
             "These are CPU rescoring checks of historical generations, before any frozen-weight replay.", "",
             "| Split | Files | Records | Decisions changed | Files with changed parse counts | Net parsed change |",
             "| --- | --- | --- | --- | --- | --- |"]
    for split, (files, n, flips, _, _) in sorted(describe(records).items()):
        delta = [x["parsed"] - x["old_parsed"] for x in records.values()
                 if x["split"] == split and x.get("old_parsed") is not None]
        changed = f"{sum(x != 0 for x in delta)} | {sum(delta):+}" if delta else "— | —"
        lines.append(f"| {split} | {files} | {n:,} | {flips} | {changed} |")
    causal = next(r for r in records.values() if r["run"] == "causal_q_colar_gen_r1_s0" and r["split"] == "gsm_hard")
    require(causal["flips"] == [461], "recheck malformed example")
    lines += ["", "GSM-Hard uses exact Decimal equality. The optional causal_q s0 prediction at index 461 "
              f"contains malformed grouping. The current parser gives {causal['correct']}/1,319 correct "
              f"and {causal['parsed']:,} parsed. "
              "The previous values are archived. Other answer panels use the task grader. "
              "Only CoT and No-CoT have full saved validation, test, SVAMP and MultiArith checks here.", "",
              "Offline question and gold order agree for those four splits and GSM-Hard. "
              "GSM-Symbolic has cross-file order checks only. The intervention files in Table 8e allow "
              "gold-order and baseline checks only. Their math parser uses the redundancy script’s "
              "numeric extraction and rounding convention, including rejection of malformed final markers. "
              "ProsQA uses normalized text matching. A dash indicates no parse-count comparison.", ""]
    return lines
