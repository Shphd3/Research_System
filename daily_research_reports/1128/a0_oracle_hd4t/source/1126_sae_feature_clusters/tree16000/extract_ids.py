from pathlib import Path
import sys, json
import numpy as np,torch
P=Path(__file__).resolve().parent; R=P.parent;D=R.parent/'1126_qwen_dclm_last_scaling';asset=R.parent/'1127_hier_teacher_50b/runtime'
sys.path.insert(0,str(D))
from extract import Runner,sae,spec
spec[2].update(model=str(asset/'model'),sae=str(asset/'sae/layer23.sae.pt'),layer=23)
small=np.load(R/'qwen_build.npz');split=np.load(D/'split.npz');tokens=np.load(D/'tokens.npy',mmap_mode='r')
ids=np.r_[small['doc'],np.random.default_rng(112727).choice(np.setdiff1d(split['build'],small['doc']),16000-len(small['doc']),False)]
assert len(set(ids))==16000 and not set(ids)&set(split['test'])
np.save(P/'build_doc.npy',ids)
out=np.lib.format.open_memmap(P/'top50.npy',mode='w+',dtype=np.uint16,shape=(len(ids),64,50));out[:len(small['doc'])]=small['j']
with torch.inference_mode():
 net=Runner(2);blocks=net.model.layers[:24]
 for i,b in enumerate(blocks):net.mount(b,f'layers.{i}')
 emb=net.tensor('model.language_model.embed_tokens.weight');w=sae(2);pos=torch.arange(64,device='cuda');mask=torch.triu(torch.full((64,64),-float('inf'),device='cuda',dtype=emb.dtype),diagonal=1)[None,None]
 for start in range(len(small['doc']),len(ids),32):
  ix=ids[start:start+32];t=torch.tensor(tokens[ix,:64],device='cuda',dtype=torch.long);h=torch.nn.functional.embedding(t,emb)
  pid=pos[None,None,:].expand(3,len(ix),-1);rot=net.rot(h,pid)
  for b in blocks:h=b(h,position_embeddings=rot,position_ids=pid[0],attention_mask=mask if b.layer_type=='full_attention' else None)
  v,j=(h.float()@w['W_enc'].T+w['b_enc']).topk(50)
  assert torch.isfinite(v).all() and (v>0).all()
  out[start:start+len(ix)]=j.cpu().numpy()
  if start%1024==512:print(start,flush=True)
 out.flush()
(P/'extract.done').write_text('16000')
