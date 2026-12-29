"""Replay the reconstruction arm with natural and batch-padded widths on CPU."""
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

    require(run.sha_file(arrow) == "a3ba963013d81a4988361853c4ad8ab7a236b501d154c9addda2ad6e58b8190f",
            "changed Arrow data")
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

    # Defer the independent vocabulary projection so the CPU can score multiple
    # singletons in one matrix product. Self- and cross-attention retain their
    # actual batch shapes. Use every token in the vocabulary.
    model.frozen_embed_weight = None

    @torch.inference_mode()
    def hidden(items):
        b = collate(items)
        ids = b["ids"]
        z, _, _ = probe.compress_embeddings_sqrt_mean(emb[ids].half(), b["mask"], ids, factor, pad)
        return model(z, ids.shape[1])

    def score(ex, ids):
        return score_prediction(tokenizer.decode(ids, skip_special_tokens=True), ex.steps, ex.answer).step_exact_acc

    rows = []
    with torch.inference_mode():
        for offset in range(0, len(dataset), 8):
            batch = dataset[offset:offset+8]
            together = hidden(batch)
            width = together.shape[1]
            lengths = [len(ids) for ids, _ in batch]
            separate = [hidden([item])[0] for item in batch]
            states = torch.cat([together.flatten(0, 1), *separate])
            decoded = torch.nn.functional.linear(states, emb).argmax(-1)
            both = decoded.split([width]*len(batch) + lengths)
            for i, (_, ex) in enumerate(batch):
                single, padded = both[len(batch)+i].tolist(), both[i].tolist()
                rows.append(dict(index=offset+i, length=lengths[i], width=width,
                                 solo=score(ex, single), batch=score(ex, padded),
                                 trimmed=score(ex, padded[:lengths[i]]),
                                 prefix_changes=sum(a != b for a, b in zip(single, padded)),
                                 solo_hash=review.digest(single), batch_hash=review.digest(padded)))
    return dict(factor=factor, checkpoint=pins[str(path)], torch=str(torch.__version__),
                tokenizer=tokenizers.__version__, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--arrow", type=Path, required=True)
    cli.add_argument("--factor", type=int, choices=frozen.FACTORS, required=True)
    args = cli.parse_args()
    print(json.dumps(audit(args.root, args.arrow, args.factor), allow_nan=False))
