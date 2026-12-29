"""Inference only. Replay the frozen BBH depth controls from authenticated local copies."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from dlm.eval.accuracy import load_generator, _task_from_meta


@torch.inference_mode()
def replay(path, destination):
    gen, ae, cond, meta = load_generator(path, device="cpu")
    task = _task_from_meta(meta)
    if (meta["task"], meta["R"], meta["m_answer"], meta["task_kwargs"]) != (
        "bbh_shuffled_objects", 32, 2, dict(n=5, max_depth=8, answer_mode="trace")
    ) or ae is not cond or Path(meta["ae_path"]).resolve() != Path("outputs/ae_bbh_r32_k8.pt").resolve():
        raise ValueError(f"unexpected BBH configuration in {path}")
    refine = meta["kind"] == "ar_refine"
    with destination.open("x") as stream:
        for depth in ((8, 4) if refine else (8, 4, 2, 1)):
            for seed in (12345, 12346, 12347):
                batch = task.sample(2048, depth=depth, rng=np.random.default_rng(seed))
                prompt = torch.as_tensor(batch.prompt)
                expected = torch.as_tensor(batch.answer)
                length = task.answer_len
                encoded = ae.encode(prompt, sample=False)
                decoded = ae.decode(ae.encode(expected, sample=False), out_len=length).argmax(-1)
                reconstructed = int(task.check(batch.prompt, decoded.numpy()).sum())
                for steps in ((1, 4, 16) if refine else (None,)):
                    for n in ((2048, 1) if seed == 12345 and depth == 8 else (2048,)):
                        torch.manual_seed(seed)
                        z = gen.sample(encoded[:n], n_target=2, **({"T": steps} if refine else {}))
                        preds = ae.decode(z, out_len=length).argmax(-1).numpy()
                        correct = task.check(batch.prompt[:n], preds)
                        row = dict(checkpoint=str(path), depth=depth, T=steps, seed=seed, n=n,
                                   correct=int(correct.sum()), reconstruction_n=2048, reconstructed=reconstructed,
                                   prompts=hashlib.sha256(batch.prompt[:n].tobytes()).hexdigest(),
                                   answers=hashlib.sha256(batch.answer[:n].tobytes()).hexdigest(),
                                   predictions=hashlib.sha256(preds.tobytes()).hexdigest(),
                                   correct_mask=np.packbits(correct).tobytes().hex(), torch=torch.__version__)
                        print(json.dumps(row), file=stream, flush=True)


if __name__ == "__main__":
    # Run in an isolated directory with the original outputs/ layout.
    from concurrent.futures import ProcessPoolExecutor
    dest = Path(sys.argv[1])
    manifest = [line.split("  ", 1) for line in Path(sys.argv[2]).read_text().splitlines()]
    if len({p for _, p in manifest}) != 13:
        raise ValueError("expected twelve generators and one codec")
    for digest, path in manifest:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"wrong checkpoint {path}")
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(replay, p, dest / (Path(p).stem + ".jsonl"))
                for _, p in manifest if Path(p).name.startswith("gen")]
        for job in jobs:
            job.result()
