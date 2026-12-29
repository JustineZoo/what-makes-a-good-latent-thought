"""Offline CPU diagnostic using the tied decoder weights only. No generation or training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import current_runs as run, frozen_eval as frozen, review_metrics as review
from scripts.current_runs import require


def audit(root, arrow, factor):
    import pyarrow as pa
    import tokenizers
    import torch
    from dlm.data.gsm8k_aug import GSM8KExample
    from dlm.eval.gsm8k_metrics import score_prediction
    from scripts import run_unified_colar_probe as probe

    pins = {k: v for v, k in (line.split("  ") for line in frozen.MANIFEST.read_text().splitlines())}

    def checked(name):
        path = root / name
        require(run.sha_file(path) == pins[str(name)], f"changed input {name}")
        return path

    raw = pa.ipc.open_stream(str(arrow)).read_all().to_pylist()
    pairs = [GSM8KExample(x["question"], x["steps"], str(x["answer"]), "", "") for x in raw]
    frozen.check_order("gsm8k", ((x.question, x.answer) for x in pairs))
    tokenizer = tokenizers.Tokenizer.from_file(str(checked("colar/models/llms/Llama-3.2-1B-Instruct/tokenizer.json")))
    tokenizer.add_special_tokens(["[PAD]"])
    pad = tokenizer.token_to_id("[PAD]")

    class Adapter:
        def encode(self, text, add_special_tokens=False):
            return tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    dataset = probe.CoLaRNewlineTraceDataset(pairs, Adapter(), max_cot_len=192)
    longest = max(len(Adapter().encode("\n".join(s.strip() for s in ex.steps if s.strip()))) for ex in pairs)
    require(len(dataset) == 1301 and longest <= 192, "unexpected trace lengths")
    path = frozen.probe_path(factor)
    weights = torch.load(checked(path), weights_only=True, map_location="cpu", mmap=True)
    emb = weights["frozen_embed_weight"]
    require(len(emb) == tokenizer.get_vocab_size() and pad == len(emb)-1, "wrong vocabulary")
    with torch.device("meta"):
        model = probe.CoLaRProbeDecoder(len(emb), emb.shape[1], 512, 224, 4,
                                       frozen_embed_weight=torch.empty_like(emb, device="meta"))
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval()
    collate = probe.make_probe_collate(pad)

    @torch.inference_mode()
    def decode(batch, single=False):
        b = collate(batch)
        ids, mask = b["ids"], b["mask"]
        if single:
            # Retain padded width while running exactly one example through the decoder.
            ids, mask = ids[:1], mask[:1]
        z, _, _ = probe.compress_embeddings_sqrt_mean(emb[ids].half(), mask, ids, factor, pad)
        return model(z, ids.shape[1]).argmax(-1).tolist()

    def score(ex, ids):
        return score_prediction(tokenizer.decode(ids, skip_special_tokens=True), ex.steps, ex.answer).step_exact_acc

    batch = dataset[:8]
    longest_item = max(batch, key=lambda item: len(item[0]))
    rows = []
    for i, together in enumerate(decode(batch)):
        ids, ex = batch[i]
        alone = decode([batch[i]])[0]
        padded = decode([batch[i], longest_item], single=True)[0]
        rows.append(dict(index=i, length=len(ids), width=len(padded), solo=score(ex, alone),
                         padded=score(ex, padded), batch=score(ex, together),
                         padded_trimmed=score(ex, padded[:len(ids)]),
                         changed_prefix_tokens=sum(a != b for a, b in zip(alone, padded)),
                         padded_matches_batch=padded == together, solo_hash=review.digest(alone),
                         padded_hash=review.digest(padded), batch_hash=review.digest(together)))
    return dict(factor=factor, checkpoint=pins[str(path)], torch=torch.__version__, tokenizer=tokenizers.__version__,
                test_steps=review.digest([x.steps for x in pairs]), longest=longest, traces=len(dataset), rows=rows)


def summarize(trial):
    rows = trial["rows"]
    require(len(rows) == 8 and [r["index"] for r in rows] == list(range(8)), "incomplete batch")
    width = max(r["length"] for r in rows)
    require(all(r["width"] == width and 0 < r["length"] <= width for r in rows), "wrong batch width")
    return dict(checkpoint=trial["checkpoint"], raw_digest=review.digest(trial),
                prefix_changes=[r["index"] for r in rows if r["changed_prefix_tokens"]],
                score_changes=[r["index"] for r in rows if r["solo"] != r["padded"]],
                after_trimming=[r["index"] for r in rows if r["solo"] != r["padded_trimmed"]],
                batch_matches=sum(r["padded_matches_batch"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Root with outputs/ and colar/ as in frozen_inputs.sha256")
    parser.add_argument("--arrow", type=Path, required=True, help="Pinned GSM8K-Aug test Arrow stream")
    parser.add_argument("--factor", type=int, choices=frozen.FACTORS, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.arrow, args.factor), indent=2, allow_nan=False))
