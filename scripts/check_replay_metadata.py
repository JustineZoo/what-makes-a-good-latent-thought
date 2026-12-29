"""Read frozen M3 checkpoint headers without loading tensors or executing a pickle."""
import hashlib
import json
from pathlib import Path
import pickletools
import re
import struct
import zipfile

from scripts import replay_panel as panel, current_runs as run, review_metrics as metrics

TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
RECORD = Path("configs/replay_metadata.json")


def pt_metadata(data):
    """Only the flat scalar cfg at the end of these protocol-2 state dictionaries."""
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(data)]
    strings = {arg: ops[i-1][1] for i, (op, arg) in enumerate(ops)
               if op in ("BINPUT", "LONG_BINPUT") and ops[i-1][0] == "BINUNICODE"}
    names = [arg for op, arg in ops if op == "BINUNICODE" and ".lora_" in arg]
    index, = [i for i, pair in enumerate(ops) if pair == ("BINUNICODE", "cfg")]
    tail = [(op, arg) for op, arg in ops[index+1:] if op not in ("BINPUT", "LONG_BINPUT")]
    run.require([op for op, _ in tail[:2]] == ["EMPTY_DICT", "MARK"] and
                [op for op, _ in tail[-3:]] == ["SETITEMS", "SETITEMS", "STOP"], "unknown checkpoint layout")
    values = []
    for op, arg in tail[2:-3]:
        if op in ("BINGET", "LONG_BINGET"):
            values.append(strings[arg])
        elif op in ("NEWTRUE", "NEWFALSE"):
            values.append(op == "NEWTRUE")
        else:
            run.require(op in ("NONE", "BINUNICODE", "BININT", "BININT1", "BININT2", "BINFLOAT"),
                        "unexpected config field")
            values.append(arg)
    cfg = dict(zip(values[::2], values[1::2], strict=True))
    run.require(len(cfg)*2 == len(values) and all(isinstance(k, str) for k in cfg), "invalid config")
    return names, cfg


def check_keys(names):
    expected = {(layer, target, side) for layer in range(16) for target in TARGETS for side in "AB"}
    found = set()
    for name in names:
        match = re.fullmatch(r"(?:llm\.)?base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\."
                             r"(\w+)\.lora_([AB])(?:\.default)?\.weight", name)
        run.require(match, f"unexpected LoRA key {name}")
        layer, block, target, side = match.groups()
        run.require((target in {"up_proj", "gate_proj", "down_proj"}) == (block == "mlp"), "wrong LoRA block")
        found.add((int(layer), target, side))
    run.require(len(names) == len(expected) and expected == found, "missing or duplicate LoRA keys")


def inspect(root, task, family, pins):
    paths = panel.inputs(task, family)
    file = root / paths[0]
    adapter = family in ("cot", "nocot")
    if adapter:
        run.require(run.sha_file(file) == pins[str(paths[0])], "changed adapter config")
        cfg = run.read(file)
        with (root / paths[1]).open("rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            run.require(0 < n < 2**20, "invalid safetensors header size")
            raw = f.read(n)
        header = json.loads(raw)
        names = [k for k in header if k != "__metadata__"]
        run.require(cfg["r"] == 128 and set(cfg["target_modules"]) == TARGETS and
                    all(header[k]["shape"][0 if ".lora_A." in k else 1] == 128 for k in names),
                    "wrong adapter rank or targets")
    else:
        with zipfile.ZipFile(file) as archive:
            entry, = [i for i in archive.infolist() if i.filename.endswith("/data.pkl")]
            run.require(entry.file_size < 2**20, "oversized metadata")
            raw = archive.read(entry)
        names, cfg = pt_metadata(raw)
        run.require(cfg["lora_r"] == 128 and set(cfg["target_modules"].split(",")) == TARGETS,
                    f"wrong rank or targets {file}")
        math = task.startswith("gsm8k")
        expected = dict(seed=int(task[-1]), epochs=10 if math else 15, batch_size=256, lr=1e-4,
                        micro_batch_size=4 if math else 2, eval_batch_size=32 if math else 16,
                        out_dir=str(paths[0].parent))
        for k, v in expected.items():
            run.require(cfg[k] == v, f"{file} {k}={cfg[k]!r}, expected {v!r}")
        if "dataset" not in cfg:
            run.require((task, family) == ("gsm8k-0", "mtp_c5") and
                        pins[str(paths[0])] == "acca88ebb870d8ae70f266515d5e7602c29b07581e550e98d95c8312010ec6fe",
                        "unidentified dataset")
        else:
            run.require(cfg["dataset"] == task.split("-")[0], f"dataset disagreement {file}")
        if len(paths) == 3:
            run.require(cfg["codec_ckpt"] == str(paths[1]) and not cfg.get("allow_failed_gate"),
                        f"wrong codec or gate override {file}")
            gate = run.read(root / paths[2])
            run.require(run.sha_file(root / paths[2]) == pins[str(paths[2])] and
                        gate.get("gate_passed") is True and .95 <= gate["dev_ceiling"]["step_exact_accuracy"] <= 1,
                        f"unconfirmed gate {file}")
    run.require(cfg["lora_alpha"] == 32, f"wrong alpha {file}")
    check_keys(names)
    return hashlib.sha256(raw).hexdigest(), ("adapter" if adapter else cfg.get("dataset", "missing"))


def source():
    return metrics.source_pin(["scripts/check_replay_metadata.py", "scripts/replay_panel.py",
                               "scripts/current_runs.py", "scripts/review_metrics.py", panel.MANIFEST])


def collect(root):
    pins = panel.input_hashes()
    headers, fields = {}, {}
    for task in panel.PANELS:
        for family in panel.families(task):
            sha, cfg = inspect(root, task, family, pins)
            fields.setdefault(cfg, []).append(task + "/" + family)
            headers[task + "/" + family] = sha
    return dict(source=source(), headers=metrics.digest(headers), fields=fields)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", action="store_true")
    result = collect(Path("."))
    if cli.parse_args().candidate:
        print(json.dumps(result, indent=2))
    else:
        run.require(result == run.read(RECORD), "M3 header drift")
        print("M3 metadata matches. Tensor contents and training execution are outside this check.")
