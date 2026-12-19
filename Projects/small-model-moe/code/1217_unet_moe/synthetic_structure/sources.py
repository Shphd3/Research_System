"""Read immutable assets and register this branch's inputs/weights in the shared catalog."""
from pathlib import Path
import os
import sys
import subprocess

HERE = Path(__file__).resolve().parent
BASE = Path('/data/250010109/Research_System/Projects/small-model-moe/code/1217_unet_moe')
sys.path.insert(0, str(BASE))
from universal import ROOT as PROJECT, REPO, read, save, check_files, digest, seal, sha, np

ROOT = PROJECT / 'synthetic_structure'
LOG = REPO / 'research/small-model-moe/main/explore/1217_unet_moe/synthetic_structure.md'
SOURCE = tuple(range(82400,82403))
DEVICE = 'cuda'


def strict(keys, destination):
    args = [flag for key in keys for flag in ('--asset',key)]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *args, '--output',
                    str(destination)], cwd=REPO, check=True)


def source_ids(worlds=SOURCE):
    return ['um1217_u53', *[f'um1217_inputs_balanced{w}' for w in worlds]]


def register(name):
    # Use 1217's locked append and identity checks. The new root is separate.
    import registry
    registry.ROOT = ROOT
    registry.register(name)


def verify(name):
    d = ROOT/name
    m = read(d/'manifest.json')
    key = 'um1217_'+name.replace('/','_')
    assert m['id'] == key
    cat = read(REPO/'assets/catalog.json')['assets']
    item, = [r for r in cat if r['id']==key]
    assert item['identity']['manifest']==str(d/'manifest.json')
    assert item['identity']['sha256']==sha(d/'manifest.json')
    check_files(d,m['files'])
    return m

