"""Fit the E16 position-balanced cut on Qwen3.5 L23's own dictionary."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from scipy import sparse
P=Path(__file__).resolve().parent
R=P.parent/'1126_sae_feature_clusters'
H=P.parent/'20261112_hier_bisection_routing/offline/cut_position_balanced/compare_ht.py'
# Bind the original pure fitting functions without importing the unrelated E16 evaluator.
import ast
# Leave margin for corpus shift before the original 1.5x load criterion.
source=H.read_text().replace('20 * right_count[candidates]', '40 * right_count[candidates]').replace('9 * len(incoming)', '19 * len(incoming)').replace('11 * len(incoming)', '21 * len(incoming)')
tree=ast.parse(source); names={'spectral_order','cut_profile','lookup_order','position_profile','split_positions','edge_stats','build'}
module=ast.Module([n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],[])
from scipy.sparse.linalg import eigsh
WIDTH=32768;CHUNK=2048;SEED=20261112
exec(compile(module,str(H),'exec'),globals())
torch.set_num_threads(3)
ids=np.load(R/'tree16000/top50.npy',mmap_mode='r').reshape(-1,50)
build_docs=np.load(R/'tree16000/build_doc.npy');assert len(set(build_docs))==16000
z=sparse.csr_matrix((np.ones(ids.size,dtype='float32'),ids.ravel().astype('int32'),np.arange(0,ids.size+1,50,dtype='int32')),shape=(len(ids),WIDTH))
z.sort_indices();xt=z.T.tocsr();bins=np.bincount(ids.ravel(),minlength=WIDTH)
inv=np.maximum(bins,1)**-.5
# Block multiplication bounds peak memory; counts and graph are identical to one full product.
parts=[]
for i in range(0,WIDTH,256):
    g=(xt[i:i+256]@z).tocoo()
    mask=g.col!=g.row+i
    parts.append(sparse.csr_matrix(((g.data[mask]*inv[g.col[mask]]*inv[g.row[mask]+i]).astype('float32'),(g.row[mask],g.col[mask])),shape=g.shape))
graph=sparse.vstack(parts,format='csr');del parts,xt,z
cal=np.load(R/'qwen_build.npz');assert set(cal['doc'])<=set(build_docs)
j=torch.from_numpy(cal['j'].reshape(-1,50).astype('int64'));v=torch.from_numpy(cal['v'].reshape(-1,50).astype('float32'))
idf=np.log(len(ids)/np.maximum(bins,1));w=np.minimum(3,idf/np.median(idf[(bins>0)&(idf>0)]));w[bins==0]=3
l,nodes=build('Qwen-HD4',graph,np.flatnonzero(bins>=20),np.flatnonzero(bins<20),w,j,v)
assert l.min()==0 and l.max()==15
np.savez_compressed(P/'teacher_map.npz',leaf=l,weight=w.astype('float32'))
from numpy import asarray
# Use the same prefix de-duplication as the previous Oracle.
fresh=np.load(R/'qwen_test.npz'); corpus_dir=R.parent/'1126_qwen_dclm_last_scaling'
corpus=np.load(corpus_dir/'tokens.npy',mmap_mode='r')
def key(i):return hashlib.blake2b(corpus[i,:32].tobytes(),digest_size=16).digest()
seen={key(i) for i in np.r_[np.load(corpus_dir/'split.npz')['build'],np.load(R/'qwen_fresh.npz')['doc']]}
keep=[]
for i in fresh['doc']:
    k=key(i);keep.append(k not in seen);seen.add(k)
assert sum(keep)>900 and set(fresh['doc'][keep]).isdisjoint(build_docs)
j=fresh['j'][keep].reshape(-1,50);scores=fresh['v'][keep].reshape(-1,50).astype('float32')*w.astype('float32')[j]
votes=np.stack([np.where(l[j]==k,scores,0).sum(1) for k in range(16)],1)
node=np.zeros(len(j),int);levels=[]
for k in (2,4,8,16):
    sums=votes.reshape(-1,k,16//k).sum(2)
    node=node*2+(sums[np.arange(len(j)),node*2+1]>sums[np.arange(len(j)),node*2])
    levels.append(np.bincount(node,minlength=k).tolist())
out=dict(graph_docs=len(build_docs),fit_docs=len(cal['doc']),heldout_docs=sum(keep),heldout_tokens=len(j),levels=levels,max_over_uniform=[max(c)*len(c)/len(j) for c in levels],fit_right_fractions=[n['dev_right_ratio'] for n in nodes],sha256=hashlib.sha256((P/'teacher_map.npz').read_bytes()).hexdigest(),feature_counts=np.bincount(l,minlength=16).tolist())
(P/'map_audit.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
assert all(.475<=x<=.525 for x in out['fit_right_fractions']) and max(out['max_over_uniform'])<=1.5 and all(min(c)>0 and sum(c)==len(j) for c in levels)
