"""Load the pinned upstream K1 model without importing its fixed-path data."""
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

from model_moe import FastGroupedSwiGLUMoE


COMMIT = "b4afee2a1c06f825197bf43f1b03447432534a6f"
ROOT = Path(__file__).resolve().parents[4] / "Projects" / "small_model"
SUBDIR = "users/HengjieCao/code/loop"
IMPORT_ORDER = (
    "loop_lm", "loop_attn_exp", "train_attn_exp", "loop_explore",
    "loop_g_explore", "loop_h_explore", "loop_i_attn_kv", "loop_k1_master",
)
SOURCE_SHA256 = {
    "loop_lm": "cfffff3e351021207eb7fdcfd5f74ed59e7415cdd3180c23c5f2411e99b74045",
    "loop_attn_exp": "2c5d838ffda333114ad8c0b2f939d41a32593cecc42a132285e1a9120836879f",
    "train_attn_exp": "21330679b680591f4a1dc4492852e24ec47a534a7b488c763771a45a3817c7c3",
    "loop_explore": "8ce13209e2a8708ad3d55126646829b46ff841aedd49832f853569a29c74f647",
    "loop_g_explore": "0b3b557e157c67db6976f11b11015824c70ab6b9c11633e625afbfb5c6fdfcda",
    "loop_h_explore": "7334d912f84bf1182e61696ee8dc3a2ec85beb99c2e72ea0facae53a1324fa4e",
    "loop_i_attn_kv": "802a16bcf5b19e4097ce77a18a7c13c242bf4c097033a71d90064ca1eaaa42f9",
    "loop_k1_master": "17a68a807951a8c5f365b633a7e75931403d3da1cba942fe170ad91a1991d4f1",
}


def _read(name):
    override = os.environ.get("ROUTING_UPSTREAM_LOOP")
    if override:
        local = Path(override) / f"{name}.py"
        path = str(local)
        content = local.read_bytes()
    else:
        relative = f"{SUBDIR}/{name}.py"
        path = str(ROOT / relative)
        content = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{COMMIT}:{relative}"],
            check=True, stdout=subprocess.PIPE,
        ).stdout
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256[name]:
        raise ValueError(f"Pinned K1 bytes differ: {path}")
    return path, content.decode()


def _only_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError("A pinned upstream import substitution no longer matches")
    return source.replace(original, replacement)


@functools.lru_cache(None)
def upstream():
    # Some upstream libraries import CLI helpers at module load. Keep those
    # definitions and defer the source machine's absolute data-path read.
    modules = {}
    original = sys.modules.get("train_qwen3_vs_loop")
    original_path = list(sys.path)
    try:
        missing_dependency = ModuleType("train_qwen3_vs_loop")
        missing_dependency.FastGroupedSwiGLUMoE = FastGroupedSwiGLUMoE
        sys.modules["train_qwen3_vs_loop"] = missing_dependency
        for name in IMPORT_ORDER:
            module = ModuleType(name)
            module.__file__, source = _read(name)
            sys.modules[name] = module
            modules[name] = module
            if name == "train_attn_exp":
                source = _only_once(source,
                    'BUCKET = torch.from_numpy(np.load(DATA / "tok_bucket.npy")).long()',
                    'BUCKET = None')
            if name == "loop_k1_master":
                source = _only_once(source,
                    '"mtp": float(torch.stack(extras).mean().detach()), "aux": float(aux.detach())',
                    '"mtp": float(torch.stack(extras).mean().detach()), "aux": float(aux.detach()), "ahead": ahead_vals')
            exec(compile(source, module.__file__, "exec"), module.__dict__)
    finally:
        sys.path[:] = original_path
        # Keep these modules importable for Torch Dynamo's compiled functions.
        # Restore the dependency alias separately because no compiled function
        # needs it and it is a locally substituted import.
        name = "train_qwen3_vs_loop"
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original
    return modules


def configure_attention(compiled=True):
    module = upstream()["loop_i_attn_kv"]
    for name in ("_softcap_core", "_joint_slots_core"):
        current = getattr(module, name)
        raw = getattr(current, "_torchdynamo_orig_callable", current)
        if not hasattr(module, f"_original{name}"):
            setattr(module, f"_original{name}", current)
        setattr(module, name, getattr(module, f"_original{name}") if compiled else raw)
