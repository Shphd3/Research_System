"""Prepare portable sequence-level statistics from original server-side evaluation files."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
E=Path('/data/250010109/MoE_Router/experiments')
sys.path.insert(0,str(E/'1126_v62_tree'))
from score import bins,EV
Q=E/'1127_qwen_hd4_oracle/runs/formal/Qwen-HD4-Oracle'
A=E/'1125_sd_moe/runs-14-2x2/A0'
H=E/'1113_hd4/variants/e16_v2/runs/HD4_T/formal'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
B=E/'20261110_a5_gain_checks/data/EVAL_bin_weights.npy'
assert digest(EV)=='bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097'
assert digest(B)=='3810f6bd413d841d3514d500dc4e9a23fb9ef7e1a96202915cd5574c923b4f99'
w=np.load(B,mmap_mode='r').reshape(1024,2048,10)
r=bins()[np.load(EV)[1:].reshape(1024,2048)]==3
ws=[np.ones_like(r),r,w[:,:,:3].sum(2),w[:,:,3:7].sum(2),w[:,:,7:].sum(2)]+[w[:,:,i] for i in range(10)]
v={'den':np.stack([mask.sum(1) for mask in ws]),'bands':np.array(['overall','rare_word','sae_low','sae_mid','sae_high']+[f'bin_{i}' for i in range(10)])}
records=[]
for tag,step in [('500M',1908),('1B',3816),('3B',11446)]:
 for model,path in [('A0',A),('Qwen-HD4-Oracle',Q),('HD4-T',H)]:
  if model=='HD4-T' and tag=='500M':continue
  if model=='A0' and tag=='500M':path=E/'1127_qwen_hd4_oracle/references/A0'
  source=path/f'positions_{step:06d}.npz'; meta=json.loads((path/f'eval_{step:06d}.json').read_text())
  with np.load(source) as z:
   if 'seq_ids' in z: np.testing.assert_array_equal(z['seq_ids'],np.arange(1024))
   x=z['loss'].reshape(1024,2048).astype(float)
  official=meta['bands']['overall']['nll'] if 'bands' in meta else meta.get('nll',meta.get('overall'))
  assert abs(x.mean()-official)<1e-5
  v[tag+'_'+model]=np.stack([(x*mask).sum(1) for mask in ws])
  records.append(dict(model=model,budget=tag,step=step,tokens=meta.get('tokens',step*262144),source=str(source),sha256=digest(source)))
np.savez_compressed(OUT/'sequence_sums.npz',**v)
(OUT/'source_index.json').write_text(json.dumps(records,indent=2))
