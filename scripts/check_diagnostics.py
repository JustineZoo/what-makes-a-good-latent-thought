"""Row-level consistency checks on the historical single-slot and semantic edit studies."""
import json
from pathlib import Path

from dlm.eval.gsm8k_metrics import score_prediction
from scripts.regrade_records import ORDER, pair_digest, require


def check_single(key, examples, raw, summaries):
    require(len(examples) == 1319 and pair_digest((r["question"], r["gold_answer"]) for r in examples)
            == ORDER["test"], "wrong cache examples")
    for i, ex in enumerate(examples):
        base = score_prediction("#### " + str(ex["pred_extracted"]), [], ex["gold_answer"], answer_only=True)
        require(i == ex["idx"] and ex["correct"] is base.answer_correct, "wrong cached answer")
    touched = {}
    for row in raw:
        i, arm, t = row["idx"], row["operator"], row["t"]
        require(0 <= i < len(examples) and 1 <= t <= row["n_latent_pred"] and key == row["model"],
                "wrong intervention index")
        ex = examples[i]
        after = score_prediction("#### " + str(row["pred_cf"]), [], ex["gold_answer"], answer_only=True)
        a, b = ex["correct"], after.answer_correct
        require(row["pred_base"] == ex["pred_extracted"] and a is row["gold_correct"] and b is row["cf_correct"],
                "incorrect baseline or intervention score")
        transitions = tuple(map(int, (a != b, a and not b, b and not a)))
        require(transitions == (row["flip"], row["r_to_w"], row["w_to_r"]), "wrong correctness flip")
        slots = touched.setdefault(arm, {})
        require((i, t) not in slots, "duplicate slot")
        slots[i, t] = transitions
    require(set(touched) == {"zero", "mean_step"} and touched["zero"].keys() == touched["mean_step"].keys(),
            "unpaired conditions")
    for arm, slots in touched.items():
        metrics = summaries[arm]["overall"]
        require(len(slots) == metrics["n"], "wrong slot denominator")
        for k, counts in zip(("flip", "r_to_w", "w_to_r"), zip(*slots.values())):
            require(sum(counts)/len(slots) == metrics[k], "wrong slot summary")


def check_semantic(rows, report):
    unique = [r for r in rows if r["has_unique_y_cf"] is True]
    require(len(rows) == report["n_eligible"] and len(unique) == report["n_unique_y_cf"], "wrong edit scope")
    require(len({(r["idx"], r["t"]) for r in rows}) == len(rows), "duplicate edit")
    require(sum(r["semantic_edit"]["local_operand_uptake"] for r in rows)/len(rows) ==
            report["local_uptake_semantic"], "wrong local uptake")
    for label, metric in (("faithful_e2e", "faithful_e2e_rate"), ("operand_copied_error", "oce_rate")):
        require(sum(r["semantic_edit"]["outcome_class"] == label for r in unique)/len(unique) == report[metric],
                "wrong outcome denominator or rate")


def check(root=Path(".")):
    sources = set()
    def read(name):
        sources.add("outputs/" + name)
        return (root / "outputs" / name).read_text()

    def rows(name):
        return [json.loads(line) for line in read(name + ".jsonl").splitlines()]

    summary = json.loads(read("causal_audit/summary.json"))["rq1"]
    for key in ("gsm8k_cot", "gsm8k_route_b", "gsm8k_colar_ca", "gsm8k_colar_c5"):
        prefix = "causal_audit/" + key
        check_single(key, rows(prefix + "_cache_test"), rows(prefix + "_rq1"), summary[key])
    folder = "rank3_semantic_edit_fp16_20261227"
    report = json.loads(read(folder + "/summary_3seed_semantic_edit.json"))["per_seed_fp16"]
    for seed in ("s0", "s1", "s2"):
        base = "v100_audit_20261226/semantic_edit_fp16" if seed == "s0" else folder
        check_semantic(rows(f"{base}/{seed}/gsm8k_route_b_semantic"), report[seed])
    return sources
