"""Shared E04 Qwen I/O and causal projections; legacy E03 is imported by path."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'1202_entity_routing'
sys.path.insert(0,str(PREV))
from qwen_train import LookupModel,SummaryWriter,TOK,arrays,compressed,dense_outputs,digest,dump,ordered,take,tensor,torchsave
from qwen_experts import ARMS,Expert,prepare_cache,run
from qwen_experiments import adapted,baseline,quota
from split_model import MODEL,rms
sys.path.remove(str(PREV))
ROOT=Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency')
DATA=Path(os.environ.get('E04_QWEN_DATA_DIR',ROOT/'data_qwen')).resolve()
OUT=Path(os.environ.get('E04_QWEN_OUT_DIR',ROOT/'results/qwen')).resolve()
if OUT==ROOT/'results/qwen' and os.environ.get('E04_QWEN_DATA_DIR') and DATA!=ROOT/'data_qwen':
    raise ValueError('A new data panel requires its own output directory to preserve the formal E04 archive')
LANG=ROOT.parent/'1202_qo_training/data'
STEPS=(0,20,40,80,120,160,240,320,400,600)
SEEDS=(17,29,43)
A0=Path('/data/250010109/MoE_Router/experiments/1115_dense_repro/A0/moe_baseline/model.py')
E04=None
_ACTIVE=None


def active_root():
    if _ACTIVE is not None:return _ACTIVE
    seal=OUT/'qualified_courses.json'
    return Path(jread(seal)['data_root']) if seal.is_file() else DATA


def use_data(path):
    global _ACTIVE
    _ACTIVE=Path(path)


def panel(split,variant='orig',distance=0):
    global E04
    if E04 is None:
        sp=importlib.util.spec_from_file_location('e04_qwen_input',HERE/'data_panel.py')
        E04=importlib.util.module_from_spec(sp);sp.loader.exec_module(E04)
    return E04.load_panel(split,variant,distance,root=active_root())


def candidates(p):
    # The 16 code values are shared across families, but each row has a different choice set.
    ids=np.full(16,-1,np.int64)
    for i,a in zip(p['global_labels'],p['answer_ids']):
        if ids[i] not in (-1,a):raise AssertionError('A global class has multiple token IDs')
        ids[i]=a
    if np.any(ids<0) or len(np.unique(ids))!=16:raise AssertionError('Expected all sixteen answer IDs')
    return ids


def init(seed):
    torch.set_num_threads(2)
    if not torch.cuda.is_available():raise RuntimeError('Qwen E04 requires an allocated GPU')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(seed);np.random.seed(seed);OUT.mkdir(parents=True,exist_ok=True)


def cpu(x):return x.detach().cpu().numpy()


def jread(path):return json.loads(Path(path).read_text())


def jsonl(path,row):
    with path.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')


def sha_array(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def immutable_json(path,record):
    import tempfile
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False,encoding='utf8') as f:
        json.dump(record,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno());name=f.name
    try:
        try:os.link(name,path)
        except FileExistsError:
            if jread(path)!=record:raise RuntimeError('Existing immutable record differs: '+str(path))
    finally:os.unlink(name)


def rare_indices(p):return np.flatnonzero(p['frequency']==1)


def balanced(p,n=8):
    return np.sort(np.concatenate([np.flatnonzero(p['combo_id']==i)[:n] for i in range(16)]))


def langs(split):
    man=jread(LANG/'language_manifest.json');p=LANG/f'language_{split}.npy'
    if digest(p)!=man['payload_sha256'][p.name]:raise ValueError('Language split SHA changed')
    return np.load(p,mmap_mode='r'),np.array([int(r['domain']) for r in csv.DictReader((LANG/f'language_{split}_rows.csv').open())])


@torch.no_grad()
def native(model,ids,pos):
    x=model.embed(ids);rope=model.rope(ids)
    for lay in model.layers:
        x=lay.finish(x,lay.attn(rms(x,lay.pre),rope))
    x=x[torch.arange(len(x),device=x.device)[:,None],pos];return rms(x,model.norm)


def logits(model,vec):return F.linear(vec.float(),model.fp32_head)


def teacher_loss(scores,teacher,target):
    ce=F.cross_entropy(scores,target)
    kl=F.kl_div(F.log_softmax(scores,dim=-1),F.softmax(teacher,dim=-1),reduction='batchmean')
    return ce,kl.clamp_min(0.)


def sparse_wiki_stream(data,indices,positions):
    lengths=positions+1
    x=np.zeros((len(indices),int(lengths.max())),np.int64)
    for j,(i,l) in enumerate(zip(indices,lengths)):x[j,:l]=data[i,:l]
    return tensor(x),tensor(positions[:,None]),tensor(data[indices,positions+1]),int(lengths.sum())


def wiki_dev_columns(full=False):
    return np.arange(63,255,1 if full else 24,dtype=int)


def wiki_dev_indices(domain,n=4):
    return np.concatenate([np.flatnonzero(domain==d)[:n] for d in np.unique(domain)])


def score_nll(model,vec,ids,pos):
    target=ids.gather(1,pos+1);out=[]
    for i in range(0,pos.shape[1],12):
        y=logits(model,vec[:,i:i+12])
        out.append(cpu(F.cross_entropy(y.transpose(1,2),target[:,i:i+12],reduction='none')))
    return np.concatenate(out,axis=1)


def gate_policy(expert,start,stats,bias=None):
    inp=F.layer_norm(start.detach().float(),(start.shape[-1],))
    feat=(inp-stats['mean'])*stats['invstd']
    raw=expert.gate(feat.clamp(-8,8))
    prob=raw.softmax(-1)
    # A0 adds the detached running bias after softmax for selection.
    rank=prob.detach()+(0 if bias is None else bias)
    choice=rank.topk(1,dim=-1).indices[...,0]
    gain=1+.15*torch.tanh(raw).mean(-1,keepdim=True)
    return gain,prob,choice


def next_bias(bias,counts,rate):
    return bias+rate*torch.sign(counts.sum()/4-counts.to(bias.dtype))


def ent(routes):
    count=np.bincount(np.asarray(routes).reshape(-1),minlength=4);p=count/count.sum()
    return float(-np.sum(p[p>0]*np.log2(p[p>0])))


def routes_for(family,gate,perm):
    return dict(shared=torch.zeros_like(family),readout=family,oracle=family,gate=gate,
                random_oracle=family[perm],random_gate=gate[perm])


def score_group(vec,model,row,classes):
    scores=dense_outputs(vec,model,row,classes)
    return scores


def merge(storage,rec):
    for k,v in rec.items():storage.setdefault(k,[]).append(np.asarray(v))


def concat(storage):return {k:np.concatenate(v) for k,v in storage.items()}


def prepare_qkv_config(seed,stage):
    return dict(seed=seed,stage=stage,device=torch.cuda.get_device_name(),precision='native BF16, full LM head FP32, TF32 disabled',
                model=str(MODEL),model_config=digest(MODEL/'config.json'),train_hash=digest(active_root()/'train.npz'),data_root=str(active_root()),
                wiki_manifest=digest(LANG/'language_manifest.json'),E03_implementation_sha256={f:digest(PREV/f) for f in ('qwen_experts.py','qwen_experiments.py','qwen_train.py')},
                code={p.name:digest(p) for p in sorted(HERE.glob('qwen_*.py'))},a0_source=str(A0),a0_sha256=digest(A0))


def qualified(seed):
    registry=OUT/'qualified_courses.json';rec=jread(registry)['seeds'][str(seed)]
    if digest(active_root()/'data_manifest.json')!=jread(registry)['data_manifest_sha256']:raise RuntimeError('Qualified dataset changed')
    cp=Path(rec['path']);res=jread(cp.parent/'result.json')
    if not res['gate'] or digest(cp)!=rec['sha256']:raise RuntimeError('Qualified shared starting model changed')
    return cp,res


def qualify(version='repair'):
    records={}
    folder='course_'+version
    first=jread(OUT/f'{folder}_{SEEDS[0]}'/'result.json')
    dr=Path(first.get('data_root',DATA))
    for s in SEEDS:
        d=OUT/f'{folder}_{s}';res=jread(d/'result.json');src=d/'adapter.pt'
        if not res['gate'] or not res['selected']:raise RuntimeError('Independent rare-pair course threshold did not pass')
        check=res['verification'][-1]
        if not .20<=check['confirmed']<=.45 or res['selected']['wiki_delta']>.05:raise ValueError('Course limits failed')
        if res.get('data_manifest',digest(dr/'data_manifest.json'))!=digest(dr/'data_manifest.json'):raise ValueError('Course used a different dataset')
        item=dict(path=str(src),sha256=digest(src),source_kind=res['source_kind'],calibration=res['selected'],independent=check)
        if version in ('auto','unhinted','clean'):
            evidence=d/(check['split']+'_chosen.npz')
            with np.load(evidence) as z:
                target1='orig_gold' if 'orig_gold' in z else 'orig_orig_gold'
                target2='key_gold' if 'key_gold' in z else 'key_orig_gold'
                same=(z['orig_pred4']==z[target1])&(z['key_pred4']==z[target2])
                if len(same)!=256 or float(same.mean())!=check['confirmed']:raise ValueError('Independent starting-pair integer check failed')
            chosen=res['selected'];wfile=d/(chosen['id']+'_wiki_dev.npz' if version in ('unhinted','clean') else f"wiki_dev_full_{chosen['step']}.npz")
            with np.load(wfile) as z:
                if z['nll'].shape!=(288,192) or z['native'].shape!=(288,192):raise ValueError('Incomplete 55,296-word Wiki gate')
                delta=float((z['nll'].astype(np.float64)-z['native']).mean())
            if abs(delta-chosen['wiki_delta'])>1e-5 or delta>.05:raise ValueError('Starting Wikipedia paired scores do not reproduce the gate')
            item['independent_recount']=dict(n=256,both=int(same.sum()),reserve_sha256=digest(evidence),wiki_dev_n=55296,wiki_dev_delta=delta,wiki_source_sha256=digest(wfile))
        records[str(s)]=item
    output=OUT/('auxiliary_signpost_courses.json' if version=='signpost' else 'qualified_courses.json')
    record=dict(method=folder,data_root=str(dr),deployment=('generated_files_and_u' if version=='auto' else 'single_native_forward'),
        data_manifest_sha256=digest(dr/'data_manifest.json'),train_sha256=digest(dr/'train.npz'),seeds=records)
    immutable_json(output,record)
