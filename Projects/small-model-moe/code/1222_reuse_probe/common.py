"""Frozen replay of the two D384 runs. Only use this script on an idle local partition."""
from pathlib import Path
import os,json,time,ast,hashlib,csv,math,sys
import numpy as np
import torch
import torch.nn.functional as F
from model import build_model,native_sdpa,softcap_sdpa,causal_mask,unit_rms
O=Path(os.environ['OUTP']);L=Path(os.environ['LPR'])
src={a:O.parent/root/'d384' for a,root in [('base','1220_pair'),('reuse','1222_v7reuse')]}
def fn(a,s):return src[a]/('run_'+a)/f'weights_{s:06d}.pt'
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as fd:
  for b in iter(lambda:fd.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def write_csv(name,rows):
 with open(L/name,'x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def setup():
 torch.manual_seed(122223)
 torch.use_deterministic_algorithms(True)
 torch.set_num_threads(3)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 torch.cuda.set_per_process_memory_fraction(.60)
 free,tot=torch.cuda.mem_get_info()
 print('cuda free',round(free/2**30,2),'of',round(tot/2**30,2),'GiB',torch.__version__)
 if free<.80*tot:raise RuntimeError('local partition busy')
def inputs():
 sm=[];configs=[]
 for arm,root in src.items():
  d=root/('run_'+arm)
  sm.append(json.loads((d/'smoke.json').read_text()))
  cfg=json.loads((d/'config.json').read_text());configs.append(cfg)
  for filename in ['val.npy','tok_bucket.npy']:
   assert sha(root/'input'/filename)==cfg['data_sha256'][filename]
  for name in ['runner.py','v7_arch.py','pair_single.py']:assert sha(root/'src'/name)==cfg['source_sha256'][name]
 for name in ['initial_model_sha256','input_sha256','row_indices']:assert sm[0][name]==sm[1][name]
 assert configs[0]['data_sha256']==configs[1]['data_sha256']
 assert dict(configs[0]['model'],reuse_initial=True)==configs[1]['model']
 x=np.load(src['base']/'input/val.npy').astype('int64')
 y=np.load(src['base']/'input/tok_bucket.npy')
 assert x.shape==(4096,1024) and np.bincount(y).tolist()==[153,3313,16066,17758,13014]
 return torch.from_numpy(x).cuda(),torch.as_tensor(y,dtype=torch.long,device='cuda')
def net_for(arm,step):
 ck=fn(arm,step)
 obj=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
 assert obj['step']==step and list(obj['arms'])==[arm]
 assert obj['config']==json.loads((ck.parent/'config.json').read_text())
 c=dict(obj['config']['model'])
 assert bool(c.get('reuse_initial',False))==(arm=='reuse')
 assert c['kv_refresh_loops']==[1,2,4,7] and c['stride']==1 and c['seed']==42
 c.update(l0_scale_max=1.6,body_scale_max=2.4)
 n=build_model('v6',c)
 n.load_state_dict(obj['arms'][arm],strict=True)
 n.stride=1;n.narrow=n.rank=n.order=n.aux_ntp=0
 n._get_block_mask=lambda t,w,d:causal_mask(t,d,w)
 n.reuse_initial=arm=='reuse'
 n=n.to('cuda').eval()
 assert n.emb.weight is n.head.weight and sum(p.numel() for p in n.parameters())==291350366
 print('checkpoint',arm,step,sha(ck),flush=True)
 return n
def ref(n,x):
 # Saved V7 forward, substituting reference kernels and returning the pre-head state.
 a='reuse' if n.reuse_initial else 'base'
 code=(src[a]/'src/v7_arch.py').read_text()
 node,=[z for z in ast.walk(ast.parse(code)) if isinstance(z,ast.FunctionDef) and z.name=='forward']
 t=ast.get_source_segment(code,node).replace('f, _ = self.ffn(','f = self.ffn(').replace('logits = self.head(self.nf(x))','return x')
 def flex(q,k,v,score_mod,block_mask,enable_gqa):return (native_sdpa if score_mod is None else softcap_sdpa)(q,k,v,block_mask)
 env=dict(torch=torch,F=F,unit_rms=unit_rms,_flex_attn_compiled=flex,_softcap_12=True)
 exec(t,env)
 return env['forward'](n,x)
pairs={3:2,6:5,9:7}
def flat(x):return x.transpose(1,2).flatten(-2)
def forward(n,x,mode='native',obs=None):
 # Observe both reads using the same scores. The unused raw read has no gradient.
 reuse=set(pairs) if n.reuse_initial else set()
 if mode=='switch':reuse=set(pairs)-reuse
 if mode in ['at3','at6','at9']:reuse=reuse^{int(mode[-1])}
 if mode=='new':reuse=set()
 if mode=='old':reuse=set(pairs)
 B,T=x.shape;c=n.cos[:,:,:T];sn=n.sin[:,:,:T]
 masks=[causal_mask(T,x.device,w) for w in (None,256)]
 X=n.emb(x);states=[unit_rms(X)];bank=[];cache={}
 for t in range(10):
  j=n.body_layer_map[t-1] if t else -1
  u=n.n1[t](X if not t else X+n.tokmix_alpha_attn[t]*n.tok_mixer_attn(t,states))
  q=n._proj_q(u,c,sn,n.body_wq[j] if t else n.attn0_wq,t,j)
  if t in (0,1,2,4,7):
   k,v=n._proj_kv(u,c,sn,n.body_wk[j] if t else n.attn0_wk,n.body_wv[j] if t else n.attn0_wv,t,j)
   bank.append(v)
   if t:
    g=n.slot_gates[len(bank)-2](u).view(B,T,4,len(bank)).softmax(-1).transpose(1,2)
    f=sum(g[...,i:i+1]*s for i,s in enumerate(bank))
  mask=masks[int(t in n.swa_loops)]
  if t==0:
   a=softcap_sdpa(q,k,v,mask)
   dx=n.attn0_wo(flat(n.yn_src(a))*n.og_l0(u))
  else:
   r0,r1=native_sdpa(q,k,torch.cat((bank[0],f),-1),mask).split(128,-1)
   if t in pairs.values():cache[t]=(k,mask,r0,r1)
   raw,final=r0,r1
   if t in pairs:
    old_k,old_mask,old0,old1=cache[pairs[t]]
    assert old_k is k and old_mask is mask
    if t in reuse:raw,final=old0,native_sdpa(q,k,f,mask)
    if mode=='oldF':final=old1
   gate=n.q_gates[t-1](u).sigmoid().transpose(1,2).unsqueeze(-1)
   direct=n.raw_scale[t-1]*flat(gate*n.yn_raw(raw))
   mix=n.og_body[j](u)*flat((1-gate)*n.yn_src(final))
   dx=n.body_wo[j](mix+direct)
   if obs is not None:
    d0=n.body_wo[j](direct);d1=n.body_wo[j](mix)
    assert (d0+d1-dx).abs().mean()<1e-5
    obs.read(t,gate,raw,final,d0,d1,dx,(r0,old0,r1,old1) if t in pairs else None)
  X=X+dx
  z=X if not t else X+n.tokmix_alpha_ffn[t]*n.tok_mixer_ffn(t,states)
  X=X+n.ffn(n.n2[t](z),t,n.shared_stage_map[t])
  states.append(unit_rms(X))
  if obs is not None:obs.layer(t,X,dx)
 return X
def check(n,x):
 with torch.no_grad():
  v=forward(n,x);w=ref(n,x)
  err=(v-w).abs().mean().item()
  a,b=(F.cross_entropy(n.head(n.nf(u[:,:-1])).flatten(0,1),x[:,1:].flatten(),reduction='none') for u in [v,w])
  le=(a-b).abs().mean().item()
  y=x.clone();y[:,211:]=y[:,211:].flip(-1)
  yalt=forward(n,y)[:,:211];ce=(yalt-v[:,:211]).abs().max().item()
  refalt=ref(n,y)[:,:211]
  cp=(refalt-w[:,:211]).abs().max().item()
  with torch.enable_grad():
   z=n.emb(x).detach().requires_grad_(True)
   hook=n.emb.register_forward_hook(lambda *args: z)
   try:
    a0=forward(n,x)[:,210]
    g,=torch.autograd.grad(a0.square().mean(),z)
    assert g[:,:211].norm().item()>0 and g[:,211:].abs().max().item()==0
   finally:hook.remove()
  print('causal grad suffix max',g[:,211:].abs().max().item(),'ref suffix perturbation',cp,'perturbed reference mae',(refalt-yalt).abs().mean().item())
  print('reference',n.reuse_initial,'hidden mae',err,'nll mae',le,'causal max',ce,flush=True)
  assert le<1e-4 and (refalt-yalt).abs().mean().item()<1e-4 and abs(ce-cp)<0.001
def mem():return round(torch.cuda.max_memory_allocated()/2**30,2)
def subset(pos):
 # Shared fitting and test positions are selected without using next-token ids.
 return pos[:,1:-1:4]
