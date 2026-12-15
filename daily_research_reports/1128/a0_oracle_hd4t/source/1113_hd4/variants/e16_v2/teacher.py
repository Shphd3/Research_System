"""Frozen teacher/SAE sparse encoding, shared by MIG precompute and evaluation."""
from pathlib import Path
import json,hashlib,os,uuid
import numpy as np
import torch
R=Path('/data/250010109/MoE_Router/experiments/20261109_atom_concentration_regularizer')
B=Path('/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline')
T=B/'runs/formal/milestones/token_033000000000/state.pt'
SAE=Path('/data/250010109/MoE_Router/experiments/20261104_moe_gate_input_sae_33b/runs/formal/sae_full_final.pt')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ids_sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().astype('<i8').tobytes()).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def save(p,x):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');torch.save(x,t);t.replace(p)
def load_teacher(device='cuda'):
 from moe_baseline.model import DenseAlignedMoE,MoeConfig
 from e16_sae_core import TopKSAE
 c=json.load(open(R/'arms/A0_reference.yaml'))
 with torch.device('meta'):m=DenseAlignedMoE(MoeConfig.from_dict(c['model']))
 s=torch.load(T,map_location='cpu',mmap=True,weights_only=False);assert s['tokens_seen']==33000000000
 m.load_state_dict(s['model'],assign=True);del s
 for b in m.blocks:
  for n,v in b.moe.named_buffers(recurse=False):
   if v.is_meta:setattr(b.moe,n,torch.zeros(v.shape,dtype=v.dtype))
 m=m.to(device).eval().requires_grad_(False)
 sae=TopKSAE.from_pretrained(SAE).to(device).eval().requires_grad_(False)
 return m,sae
@torch.inference_mode()
def encode(m,sae,x,bf16=False):
 cap=[];hook=m.blocks[7].norm2.register_forward_hook(lambda _m,_a,y:cap.append(y))
 try:
  with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):m.forward_features(x)
 finally:hook.remove()
 # Avoid materializing latent/reconstruction arrays for every token.
 ii=[];vv=[];u=cap[0].reshape(-1,1024)
 for chunk in u.split(1024):
  with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
   v,i=torch.topk(torch.relu(sae.encoder(chunk.float())),32,dim=-1,sorted=False)
  ii.append(i);vv.append(v.float())
 return torch.cat(ii),torch.cat(vv)
def score(i,v,frozen):
 mu=frozen['centroids'].to(i.device);p=frozen['p'].to(i.device)
 a=v/v.norm(dim=-1,keepdim=True).clamp_min(1e-30)
 s=(mu[:,i].permute(1,2,0)*a[:,:,None]).sum(1)
 r=(v*p.clamp_min(1e-30).log()[i]).sum(-1)/v.sum(-1).clamp_min(1e-30)
 return s,r


def load_ht_tree(device, verify=False):
    """Freeze HT's cut-A assignments and the A5 vote weights as separate assets."""
    cut = Path('offline/ht_tree.pt')
    weights = R / 'data/atom_groups.pt'
    cut_manifest = json.loads(cut.with_name('ht_tree_manifest.json').read_text())
    weights_manifest = json.loads((R / 'evidence/atom_groups.json').read_text())
    if verify:
        if sha(cut) != cut_manifest['sha256'] or sha(weights) != weights_manifest['file_sha256']:
            raise RuntimeError('Frozen HT tree or A5 vote weights failed SHA-256 verification')
    tree = torch.load(cut, map_location='cpu', weights_only=False)
    groups = torch.load(weights, map_location='cpu', weights_only=False)
    return dict(leaf=tree['leaf'].to(device), weight=groups['w'].to(device)), dict(
        ht_tree_sha256=cut_manifest['sha256'],
        a5_groups_sha256=weights_manifest['file_sha256'],
        a5_vote_weights_sha256=weights_manifest['w_sha256'],
    )


def offline_paths(indices, values, tree, bias=None):
    """Independent CPU prefix traversal for a small path qualification sample."""
    i = indices.detach().cpu().numpy()
    v = values.detach().cpu().numpy().astype(np.float64)
    leaf = tree['leaf'].cpu().numpy()[i]
    votes = v * tree['weight'].cpu().numpy()[i]
    bias = np.zeros(15, dtype=np.float32) if bias is None else bias.detach().cpu().numpy()
    parent = np.zeros(len(i), dtype=np.int64)
    results = []
    for shift, offset in zip((3, 2, 1, 0), (0, 1, 3, 7)):
        level_id = leaf >> shift
        left = parent[:, None] * 2
        left_score = np.where(level_id == left, votes, 0).sum(axis=1)
        right_score = np.where(level_id == left + 1, votes, 0).sum(axis=1)
        parent = left[:, 0] + (right_score - left_score + bias[offset + parent] > 0)
        results.append(parent)
    return torch.from_numpy(np.stack(results, axis=1)).to(indices.device)
