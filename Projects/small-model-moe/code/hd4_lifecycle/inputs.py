"""Frozen sources and common EVAL/DEV probe selections."""
from pathlib import Path
import hashlib,json
import numpy as np

EXP=Path('/data/250010109/MoE_Router/experiments')
OUT=EXP/'1130_hd4_oracle_decay'
BASE=EXP/'20261031_dense_order_aligned_moe_baseline'
ORACLE=EXP/'1127_qwen_hd4_oracle'
NARROW=EXP/'1129_narrow896_shared_fine'
COS=EXP/'1130_cosine22_distill'
HD=EXP/'1113_hd4/variants/e16_v2'
A0_R03=EXP/'20261109_teacher_routing_signal_concentration/runs/A0'
OLD=EXP/'1125_sd_moe/runs-14-2x2/A0'
TREE=EXP/'1113_hd4/e16_tree'
DATA=EXP/'20261109_atom_concentration_regularizer/data'
BINS=EXP/'20261110_a5_gain_checks/data/EVAL_bin_weights.npy'
UNIGRAM=EXP/'1118_narrow_expert_train/1118-training-unigram.npz'
TEACHER_BUILD=EXP/'1126_sae_feature_clusters/tree16000/top50.npy'
TOK_SHA='bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097'
BINS_SHA='3810f6bd413d841d3514d500dc4e9a23fb9ef7e1a96202915cd5574c923b4f99'
SEQ=2048
SEED=113023
PROBE_N=96
SAMPLE=48
GRAD_N=32
GRAD_WIDTH=64
MILE={250_000_000:954,500_000_000:1908,1_000_000_000:3816,3_000_000_000:11446}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(16<<20),b''):
            h.update(block)
    return h.hexdigest()

def write_npz(path,**items):
    p=path.with_suffix('.tmp')
    with p.open('wb') as f:
        np.savez(f,**items)
    p.replace(path)

def chosen(split):
    rng=np.random.default_rng(SEED+(split=='DEV'))
    seqs=np.sort(rng.choice(1024,PROBE_N if split=='EVAL' else 32,replace=False))
    offsets=np.sort(rng.choice(SEQ,SAMPLE,replace=False))
    return seqs, offsets

def rare_flags():
    expected=json.loads(UNIGRAM.with_suffix('.json').read_text())['sha256']
    assert digest(UNIGRAM)==expected
    with np.load(UNIGRAM) as u:
        counts=u['counts']
    order=np.lexsort((np.arange(len(counts)),-counts))
    midpoint=(np.cumsum(counts[order])-.5*counts[order])/counts.sum()
    out=np.empty(len(counts))
    out[order]=midpoint
    return out

def e16_split(split, seqs):
    idx, val=[],[]
    for seq in seqs:
        shard=seq//32
        if not idx or shard!=last:
            with np.load(TREE/'shards'/f'{split}_{shard:02}.npz') as f:
                all_i,all_v=f['indices'],f['values']
            last=shard
        s=slice((seq%32)*SEQ,(seq%32+1)*SEQ)
        idx.append(all_i[s].astype(np.int16))
        val.append(all_v[s]>0)
    return np.stack(idx),np.stack(val)
