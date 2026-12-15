"""E04 Qwen opaque-code conflict panel. All positions are zero-based."""
from pathlib import Path
import json
import numpy as np

ROOT = Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency/data_qwen')
E03 = Path('/data/250010109/MoE_Router/experiments/1202_entity_routing/data')
CODES = tuple(c+c for c in 'ABCDEFGHIJKLMNOP')
FREQ = (16,8,3,1)
VARIANTS = ('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit')
PEOPLE_CODES = ('AX','BX','CX','DX','EX','FX','GX','HX','LX','MX','NX','PX','RX','SX','TX','ZX')
# Components are shared by two of the four operators. Cue alphabets are
# disjoint from fact-table tags and answer codes; formatting varies by shell.
CUES = (('vk','zf'),('xj','qp'))
TEMPLATES = ('? {a} {b} | {p}', '[ {p} ] {b} . {a}',
             '{b} :: {p} :: {a} ?', '({a}/{p}) ~ {b}')
FIRST = ('@','#')
SECOND = ('&','%')


def filename(split,variant='orig',distance=0):
    if split not in ('train','val','test','course_reserve1','course_reserve2','auto_reserve1','auto_reserve2','diagnostic') or variant not in (*VARIANTS,'hop1_edit','hop1_irrel') or distance not in (0,128,256):
        raise ValueError((split,variant,distance))
    return split+('' if variant=='orig' else '_'+variant)+('' if distance==0 else f'_plus{distance}')+'.npz'


def ref(split):
    if split in ('calibration','calib'):return 'val',slice(0,1024)
    if split in ('validation','dev'):return 'val',slice(1024,2048)
    if split=='confirmation':return 'test',slice(None)
    if split in ('train','val','test','course_reserve1','course_reserve2','auto_reserve1','auto_reserve2','diagnostic'):return split,slice(None)
    raise ValueError(split)


def load_panel(split,variant='orig',distance=0,root=None):
    base,selection=ref(split)
    with np.load((Path(root) if root else ROOT)/filename(base,variant,distance),allow_pickle=False) as data:
        return {key:data[key][selection] for key in data.files}


def load_text(split,root=None):
    base,selection=ref(split)
    with ((Path(root) if root else ROOT)/(base+'.jsonl')).open() as f:
        return [json.loads(line) for line in f][selection]


def codebook(root=None):
    return np.asarray(json.loads(((Path(root) if root else ROOT)/'vocab.json').read_text())['codebook_ids'],dtype=np.int64)
