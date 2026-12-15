"""Verify immutable paired panels and the on-device paths used by E02."""
import hashlib
import json
from pathlib import Path
import socket
import sys
import numpy as np
from dispatch import ROOT, save

OLD = ROOT.parent / "1201_spectral_training"
DATA = OLD / "data"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "1201_spectral_training"))
from data_panel import parse_and_score, TOKENIZER
from tokenizers import Tokenizer


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def run():
    manifest = json.loads((DATA / "manifest.json").read_text())
    tok = Tokenizer.from_file(str(TOKENIZER))
    inputs = {}
    for key, expected in manifest["files"].items():
        digest = sha(DATA / key)
        if digest != expected["sha256"]:
            raise ValueError(key)
        inputs[key] = digest
    fingerprints = {}
    counts = {}
    for name in ("train", "val", "test"):
        hashes = set()
        n = 0
        with (DATA / (name + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                u, z, answer = parse_and_score(r["prompt"])
                if (u, z, answer) != (r["gold"]["middle"], r["gold"]["end"], r["answer"]):
                    raise ValueError(r["id"])
                hashes.update(r["fingerprints"])
                n += 1
        counts[name] = n
        fingerprints[name] = hashes
    leakage = {a + "_" + b: len(fingerprints[a] & fingerprints[b])
               for a, b in (("train","val"), ("train","test"), ("val","test"))}
    if any(leakage.values()):
        raise ValueError(leakage)
    with np.load(DATA / "test.npz") as orig, np.load(DATA / "test_ctrl.npz") as ctrl, np.load(DATA / "test_flip.npz") as flip:
        counters = {"critical_changes_answer": 0, "irrelevant_keeps_answer": 0}
        for i in range(len(orig["labels"])):
            base = int(orig["labels"][i])
            for edited, critical in ((flip, True), (ctrl, False)):
                u, z, y = parse_and_score(tok.decode(edited["input_ids"][i].tolist()))
                target = tok.encode(" " + y, add_special_tokens=False).ids
                if target != [int(edited["labels"][i])] or (base != target[0]) != critical:
                    raise ValueError((i, u, z, y))
                counters["critical_changes_answer" if critical else "irrelevant_keeps_answer"] += 1
    model = Path("/mnt/bucket/109_cache_dir/model_cache/Qwen")
    paths = [model / "Qwen3.5-2B-Base"/"config.json", model / "Qwen3.5-2B-Base"/"model.safetensors-00001-of-00001.safetensors"]
    paths += [model/"SAE-Res-Qwen3.5-2B-Base-W32K-L0_50"/f"layer{i}.sae.pt" for i in (12,15)]
    natural = OLD.parent / "1130_long_range_reasoning" / "round3_nonlexical_mlp_trace"
    hashes = {p.name: sha(p) for p in [natural/"proof_panel.jsonl", natural/"natural_panel.jsonl",
               natural/"proof_candidates.jsonl", natural/"proof_certificates.jsonl", DATA/"manifest.json",
               OLD/"decision"/"paired_summary.csv", OLD/"experts"/"paired_three_seeds.csv"]}
    receipt = dict(host=socket.gethostname(), inputs=inputs, counts=counts, overlap=leakage, edits=counters,
                   source_hashes=hashes, first_token=tok.decode([int(np.load(DATA/"test.npz")["input_ids"][0,0])]),
                   model_and_sae_paths={str(p):p.is_file() for p in paths})
    save(ROOT / "receipts" / ("input_audit_" + socket.gethostname() + ".json"), receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ("inputs","source_hashes")}), flush=True)


if __name__ == "__main__":
    run()
