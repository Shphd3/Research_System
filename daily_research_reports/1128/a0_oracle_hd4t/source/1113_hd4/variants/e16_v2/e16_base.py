"""Read the E16 SAE's frozen Qwen3 Layer 27 MLP input, then vote on the prior HT tree."""

import json
from pathlib import Path

import torch

from e16_sae_core import TopKSAE
from teacher import sha

EXPERIMENTS = Path(__file__).resolve().parents[1]
if EXPERIMENTS.name != "experiments":
    EXPERIMENTS = Path("/data/250010109/MoE_Router/experiments")
BASE = Path("/data/250010109/model_cache/Qwen3-0.6B-Base-official")
SAE = EXPERIMENTS / "20260903_a15_13_e16_dclm_final_layer_sae/runs/full-20260903T150734Z/sae_full_final.pt"
TREE = EXPERIMENTS / "20261112_hier_bisection_routing/offline/ht_tree.pt"
ATOM_GROUPS = EXPERIMENTS / "20261109_atom_concentration_regularizer/data/atom_groups.pt"
LAYER = 27


class MLPInputCaptured(Exception):
    """Finish the frozen teacher forward as soon as the SAE input is reached."""

    def __init__(self, activation):
        super().__init__()
        self.activation = activation


def load_teacher(device="cuda"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE), local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).model
    if len(model.layers) != LAYER + 1 or model.config.hidden_size != 1024:
        raise ValueError("Expected the original 28-layer Qwen3-0.6B Base")
    sae = TopKSAE.from_pretrained(SAE)
    if (sae.d_model, sae.n_latents, sae.k) != (1024, 30000, 32):
        raise ValueError("E16 SAE geometry differs from 1024 → 30000 TopK32")
    return model.to(device).eval().requires_grad_(False), sae.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def encode(model, sae, input_ids, bf16=True):
    def take_input(_module, args):
        raise MLPInputCaptured(args[0])

    hook = model.layers[LAYER].mlp.register_forward_pre_hook(take_input)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=input_ids.is_cuda and bf16):
            model(input_ids=input_ids, use_cache=False)
    except MLPInputCaptured as captured:
        rows = captured.activation.reshape(-1, sae.d_model)
    else:
        raise RuntimeError("Frozen Qwen3 did not reach E16's pre-MLP hook")
    finally:
        hook.remove()
    indices, values = [], []
    for chunk in rows.split(1024):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=input_ids.is_cuda and bf16):
            value, index = torch.topk(torch.relu(sae.encoder(chunk.float())), sae.k, dim=-1, sorted=False)
        indices.append(index)
        values.append(value.float())
    return torch.cat(indices), torch.cat(values)


def load_ht_tree(device, verify=True):
    """Reuse HA5-T's frozen leaf assignment and vote weights by exact identity."""
    cut_manifest = json.loads(TREE.with_name("ht_tree_manifest.json").read_text())
    group_manifest = json.loads((ATOM_GROUPS.parents[1] / "evidence/atom_groups.json").read_text())
    if verify and (sha(TREE) != cut_manifest["sha256"] or sha(ATOM_GROUPS) != group_manifest["file_sha256"]):
        raise RuntimeError("Frozen HA5-T tree or vote weights failed SHA-256 verification")
    tree = torch.load(TREE, map_location="cpu", weights_only=False)
    groups = torch.load(ATOM_GROUPS, map_location="cpu", weights_only=False)
    if tree["leaf"].shape != (30000,) or groups["w"].shape != (30000,):
        raise ValueError("Expected 30,000 ordinal IDs in the inherited tree and vote weights")
    return dict(leaf=tree["leaf"].to(device), weight=groups["w"].to(device)), dict(
        ht_tree_sha256=cut_manifest["sha256"], a5_groups_sha256=group_manifest["file_sha256"],
        a5_vote_weights_sha256=group_manifest["w_sha256"],
    )
