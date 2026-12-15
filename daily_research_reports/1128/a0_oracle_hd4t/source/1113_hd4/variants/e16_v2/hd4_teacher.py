"""Use a native-FP32 E16 TopK32 encoder and its matching frozen hierarchy."""

import json
from pathlib import Path

import torch

from e16_base import BASE, SAE
from e16_native import encode as encode_native, load_teacher
from teacher import sha

TREE = Path(__file__).resolve().parent / 'assets' / 'e16_tree.pt'
ATOM_GROUPS = TREE  # This release stores leaf IDs and weights in one E16 artifact.
TEACHER_LABEL = 'Qwen3-0.6B BF16 and native FP32 E16 TopK32'
TEACHER_HOOK = 'layer 27 MLP input'


def encode(model, sae, input_ids, bf16=True):
    return encode_native(model, sae, input_ids)


def load_ht_tree(device, verify=True):
    manifest_path = TREE.with_name('e16_tree_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('passed') is not True:
        raise RuntimeError('The rebuilt E16 tree did not pass its offline preflight')
    if verify and sha(TREE) != manifest['sha256']:
        raise RuntimeError('Frozen E16 hierarchy failed SHA-256 verification')
    weights = torch.load(TREE, map_location='cpu', weights_only=False)
    leaf, weight = weights['leaf'], weights['weight']
    if leaf.shape != (30000,) or weight.shape != (30000,) or not torch.isfinite(weight).all():
        raise ValueError('Expected 30,000 finite E16 tree coordinates')
    return dict(leaf=leaf.to(device), weight=weight.to(device)), dict(
        teacher=TEACHER_LABEL, teacher_checkpoint=str(BASE), sae_checkpoint=str(SAE),
        teacher_hook=TEACHER_HOOK, teacher_precision='BF16 model and native FP32 SAE encoder',
        e16_tree_sha256=manifest['sha256'], e16_tree_manifest_sha256=sha(manifest_path))
