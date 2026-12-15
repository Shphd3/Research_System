"""Copy verified project sources and pin the reused A0 trainer plus runtime assets."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import sys

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1<<22), b""):
            h.update(chunk)
    return h.hexdigest()

if __name__ == "__main__":
    root = Path(sys.argv[1])
    here = Path(__file__).resolve().parent
    cfg = json.loads((here/"config.json").read_text())
    assert json.loads((root/"evidence/local_check.json").read_text())["student_parameters"] == cfg["expected_parameters"]
    out = root/"release"
    out.mkdir()
    base = root.parent/"20261031_dense_order_aligned_moe_baseline"
    deps = json.loads((root.parent/"1129_narrow896_shared_fine/release/release.json").read_text())
    manifest = {k:v for k,v in deps.items() if Path(k).is_absolute()}
    for file in ("config.json","model.py","train_candidate.py","worker.py","heldout.py","run_acp_worker.sh","local_check.py"):
        copyfile(here/file,out/file)
        manifest[file] = sha(out/file)
    t = Path(cfg["teacher"])
    for path in (t/"model.safetensors", t/"config.json", t/"tokenizer.json"):
        manifest[str(path)] = sha(path)
    assert manifest[str(t/"tokenizer.json")] == sha(Path(cfg["tokenizer_name_or_path"])/"tokenizer.json")
    (out/"release.json").write_text(json.dumps(manifest, sort_keys=True, indent=2))
