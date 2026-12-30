"""Reconcile saved probe prefixes and logic summaries without changing production scoring."""
from __future__ import annotations

import argparse
from fractions import Fraction
import math
from pathlib import Path

from dlm.eval.gsm8k_metrics import compute_step_decodability, extract_steps, score_prediction
from scripts import check_provenance as prior, current_runs as run, review_metrics as metrics
from scripts.current_runs import require

RECORD = Path("configs/score_recovery.json")
PROOF = Path("outputs/audit_rescores_20261225/prontoqa_v2_sample_proofs.json")
TOKENIZER = "colar/models/llms/Llama-3.2-1B-Instruct/tokenizer.json"


def source():
    return metrics.source_pin(["scripts/check_score_recovery.py", prior.RECORD, "scripts/check_provenance.py",
                               "scripts/run_residual_rescores.py", "dlm/data/chunking.py",
                               "dlm/eval/gsm8k_metrics.py", "configs/probe_evidence.json"])


def recovered_mean(rows, mode, index, new):
    require(mode in ("solo", "batch") and 0 <= index < len(rows) and 0 <= new <= 1, "bad scope")
    return math.fsum(new if j == index else row[mode] for j, row in enumerate(rows)) / len(rows)


def probes(trials, tok):
    # Compare the observed prefix only. Preserve all other step decisions, even
    # predictions containing fractions on rows with ordinary numeric gold.
    widths = run.read(Path("configs/probe_evidence.json"))["widths"]
    audit = run.read(prior.RECORD)["math"]
    require(audit["coverage"]["test"]["unreadable"] == 1, "fraction scope changed")
    index = audit["fraction"]["nonempty_index"]
    gold = ["<<1+3=4>>", "<<3/4=3/4>>", "<<60-45=15>>"]
    result = {}
    for factor, ref in widths.items():
        rows = run.read(trials / f"f{factor}.json")["rows"]
        require(metrics.digest(rows) == ref["paired_sha256"] and len(rows) == ref["n"], "changed trial")
        row = rows[index]
        # Both strings were observed in the CPU replay. Require an exact token
        # hash for each candidate rather than inferring a prediction from gold.
        candidates = ["\n".join(gold), "<<1+3=4>>\n<<3/4/4=4>>\n<<60-45=15>>"]
        matches = [s for s in candidates if metrics.digest(tok.encode(s, add_special_tokens=False).ids)
                   == row["solo_hash"]]
        require(len(matches) == 1 and row["index"] == index and row["prefix_changes"] == 0 and
                row["width"] >= row["length"] == len(tok.encode(matches[0], add_special_tokens=False).ids),
                "unconfirmed probe prefix")
        text = matches[0]
        old = score_prediction(text, gold, "15").step_exact_acc
        require(old == row["solo"] == row["batch"] == row["trimmed"] == 2/3, "changed original scores")
        parsed = extract_steps(text)
        require(len(parsed) == 3 and parsed[0][2] == 4 and parsed[2][2] == 15, "unexpected steps")
        new = (2 + int(Fraction(parsed[1][1]) == Fraction(3, 4))) / 3
        scores = {mode: recovered_mean(rows, mode, index, new) for mode in ("solo", "batch")}
        require(math.isclose(scores["batch"] - scores["solo"], ref["batch"] - ref["solo"],
                             abs_tol=1e-14, rel_tol=0), "changed width difference")
        result[factor] = dict(prefix=row["solo_hash"], middle=parsed[1][1], step_score=new, **scores)
    return result


def stop_events(fr):
    events = fr["step_events"]
    n = len(events)
    require(0 < n == fr["n_latents"] == len(fr["fr_chunk_texts"]) and
            fr["stopped_on_sep"] is True and fr["stop_step"] == n-1 and fr["sep_token"] == "###",
            "bad stop metadata")
    for i, e in enumerate(events):
        require(e["step"] == i and e["is_stop_sep"] is (i == n-1) and
                (e["eol_tok_id"] == fr["sep_token_id"]) == (i == n-1), "early or missing separator")
    return n


def proof_records(root, tok=None):
    from dlm.data.chunking import build_codec_chunks

    path = root / PROOF
    data = run.read(path)
    dataset = root / data["test_path"]
    require(data["test_path"] == "data/prontoqa/prontoqa_test.json" and
            data["run_dir"] == "outputs/m3_prontoqa_v2_rb_gen_15ep_s0", "wrong sample source")
    gold = run.read(dataset)
    out = root / "logs/rescore_p34_1156580.out"
    err = out.with_suffix(".err")
    require("[prontoqa-proofs] Loading " + data["run_dir"] + " on cuda (torch.bfloat16) for 5 examples"
            in out.read_text() and "(E2E=5/5, stopped_on_sep=5/5)" in out.read_text()
            and "Traceback" not in err.read_text(), "missing proof output")
    require(len(data["examples"]) == data["n_examples"] == data["n_e2e_correct"] ==
            data["n_stopped_on_sep"] == 5, "short proof file")

    class Adapter:
        def encode(self, text, add_special_tokens=False):
            return tok.encode(text, add_special_tokens=add_special_tokens).ids

    counts = []
    for i, row in enumerate(data["examples"]):
        ex, fr = gold[i], row["stage2_fr"]
        require((row["idx"], row["question"], row["gold_steps"], row["gold_answer"]) ==
                (i, ex["question"], ex["steps"], ex["answer"]), "wrong proof example")
        n = stop_events(fr)
        chunks = row["stage1_gold_chunks"]
        trace = " ".join(ex["steps"])
        require(chunks == row["stage1_decoded_chunks"] == row["stage2_tf_chunks"] == fr["fr_chunk_texts"]
                and "".join(chunks) == trace == row["stage1_decoded_trace"] ==
                row["stage2_tf_trace"] == fr["fr_joined_trace"], "inconsistent decoded chunks")
        scores = compute_step_decodability(fr["fr_joined_trace"], ex["steps"])
        require(scores == row["fr_decodability"] and scores["n_gold_steps"] == 11 and
                scores["all_steps_full_match"] is True and row["fr_step_exact_acc"] == 1, "incorrect proof")
        ids = fr["raw_answer_token_ids"]
        require(row["e2e_correct"] is True and fr["raw_answer_text"] == "Answer:" + ex["answer"] and
                fr["extracted_answer"] == ex["answer"] and fr["answer_hit_eos"] is True, "wrong answer")
        if tok is not None:
            parts = build_codec_chunks(ex["steps"], Adapter(), "compute_aware", c_expr=12, c_res=4,
                                       max_cot_len=10000)
            require([tok.decode(p) for p in parts] == chunks and tok.decode(ids) == fr["raw_answer_text"]
                    and tok.id_to_token(ids[-1]) == "<|eot_id|>" and
                    tok.decode([fr["sep_token_id"]]) == "###" and
                    all(tok.decode([e["eol_tok_id"]], skip_special_tokens=False) == e["eol_tok_text"]
                        for e in fr["step_events"]), "token mismatch")
        counts.append(n)
    return dict(latents=counts, proof=run.sha_file(path), test=run.sha_file(dataset),
                stdout=run.sha_file(out), stderr=run.sha_file(err))


def logic(root):
    result = {}
    for ds, n in (("prontoqa", 800), ("prosqa", 500)):
        saved = run.read(prior.RECORD)["labels"][ds]
        require(prior.error_labels(root, ds) == saved, "changed logic scores")
        path = root / f"data/{ds}/{ds}_test.json"
        splits = run.read(Path("configs/offline_review.json"))["evidence"]["datasets"]
        require(run.sha_file(path) == splits[ds]["files"]["test"], "logic dataset changed")
        gold = run.read(path)
        require(len(gold) == n, "wrong logic split")
        errors = {}
        for name in saved["all_malformed"]:
            directory = root / "outputs" / name
            if "_nocot_" in name:
                row = run.read(directory / "metrics.json")["test"]
            else:
                row = run.read(directory / f"metrics_{ds}.json")
                require(len(row["sample_predictions"]) == 5, "missing sample answers")
                for obs, ex in zip(row["sample_predictions"], gold):
                    pred = prior.grade.field(obs["raw_pred"])
                    score = score_prediction("#### " + pred, [], obs["gold"], answer_only=True)
                    require(ex["answer"].rstrip(".") == obs["gold"] and pred == obs["extracted"] and
                            score.answer_correct is obs["correct"], "incorrect sample answer")
            errors[name] = n - round(row["answer_accuracy"] * n)
        require(len(errors) == 18 and sum(errors.values()) == n * len(errors) - saved["correct"],
                "answer complement mismatch")
        result[ds] = errors
    return result


def collect(root, trials, tokenizer):
    import tokenizers
    pins = dict(line.split("  ")[::-1] for line in Path("configs/frozen_inputs.sha256").read_text().splitlines())
    require(run.sha_file(tokenizer) == pins[TOKENIZER], "wrong tokenizer")
    tok = tokenizers.Tokenizer.from_file(str(tokenizer))
    return dict(source=source(), fractions=probes(trials, tok), proofs=proof_records(root, tok),
                incorrect=logic(root))


def check_host(root):
    saved = run.read(RECORD)
    require(saved["proofs"] == proof_records(root) and saved["incorrect"] == logic(root),
            "changed proof or answer evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "trials", "tokenizer"):
        parser.add_argument("--" + arg, required=True, type=Path)
    require(collect(**vars(parser.parse_args())) == run.read(RECORD), "score recovery differs")
    print("Matched fraction sensitivity, answer complements and proof samples only.")
