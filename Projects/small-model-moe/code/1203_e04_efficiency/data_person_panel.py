"""Independent target-identity stress panel, indexed by split, edit and added-token distance."""
from pathlib import Path
import numpy as np

ROOT=Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency/data_qwen_person_audit')
VARIANTS=('orig','key_edit','query_edit','query_key_edit','matched_ctrl_orig','matched_ctrl_edit','query_ctrl_orig','query_ctrl_edit',
          'noise_wrong','noise_wrong_key','noise_equal','noise_equal_key','noise_rotated','noise_rotated_key')
SPLITS=('calibration','confirmation')


def file(split,variant,distance,kind):
    if split not in SPLITS or variant not in VARIANTS or distance not in (0,128,256):raise ValueError((split,variant,distance))
    return f'{split}_{variant}_d{distance}_{kind}.npz'


def load_panel(split,variant='orig',distance=0,root=None):
    with np.load((Path(root) if root else ROOT)/file(split,variant,distance,'panel'),allow_pickle=False) as z:return {k:z[k] for k in z}


def load_sidecar(split,variant='orig',distance=0,root=None):
    with np.load((Path(root) if root else ROOT)/file(split,variant,distance,'actors'),allow_pickle=False) as z:return {k:z[k] for k in z}
