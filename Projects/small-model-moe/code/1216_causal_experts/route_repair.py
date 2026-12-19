"""A8. Isolate sparse directions useful for routing, without next-token information."""
from util import *
from real_results import verify,dump
from routing_neighbors import trace,STEPS,BATCH
from functional_sae import centered_router
from topk_sae import TopKSAE
from sae_fit import dense_codes
from confirm import restore
from atom_patch import greedy,rotate
import torch,sys
import torch.nn.functional as F

BASES=['axis','pca','svd','sae61','sae62','rot61','rot62','score61','score62']
CONTROLS=['recipient','donor']
SETS=[a+str(k) for a in BASES for k in (1,4)]+['sae61full','sae62full','axisfull','donorfp32']
LIB=ROOT/'a4_groups'
FUNCTION=ROOT/'a5_groups'
DOCS=ROOT/'corpus_second'
def pm(k):
    return np.load(LIB/(k+'.npz'))
def load_sae(name):
    path=(FUNCTION if name.startswith('score') else LIB)/name
    obj=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    m=TopKSAE(**obj['config']['shape'])
    assert obj['config']['shape']==dict(width=2048,dim=256,k=32)
    assert obj['step']==obj['config']['steps']==3072
    m.load_state_dict(obj['model'])
    return m.cuda().eval().requires_grad_(False)

def reconstruct_gate(logits,bias):
    """Same biased choices, original soft weights on selected entries."""
    s=logits.reshape(-1,32,4)
    idx=(s+bias).topk(2,dim=-1).indices
    return torch.zeros_like(s).scatter(-1,idx,s.gather(-1,idx).softmax(-1))
def cscore(l):
    v=l.reshape(-1,32,4)
    return (v-v.mean(-1,keepdim=True)).flatten(1)
def provenance():
    p=verify(LIB)
    for f in (FUNCTION,DOCS,ROOT/'text'):verify(f)
    q=json.load(open(FUNCTION/'manifest.json'))
    assert q['parent']==sha(LIB/'manifest.json') and q['checkpoint']==p['weights']
    assert json.load(open(LIB/'selection.json'))['eval_hash']==sha(DOCS/'manifest.json') and p['weights']==sha(Path(p['parent'])/'final.pt')
    assert p['source']==sha(ROOT/'text/manifest.json')
    return p

@torch.no_grad()
def prepare(tag,pilot=0):
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    src=provenance()
    d=ROOT/tag
    d.mkdir()
    for name in ['route_repair','functional_sae','routing_neighbors','atom_patch','topk_sae','sae_fit','grouped_layers']:
        shutil.copy(HERE/(name+'.py'),d)
    m=restore(Path(src['parent'])).requires_grad_(False)
    assert m.fair_groups==32 and m.fair_style=='top' and m.fair_balance=='bal'
    docs=np.load(DOCS/'eval.npy')
    # Reconstruct the original 16 states for each of the 8192 held-out windows.
    mat=pm('matches');i,j=np.nonzero(mat['valid'])
    if pilot:
        rows=np.linspace(0,len(i)-1,pilot).astype(int)
        i,j=i[rows],j[rows]
    else:assert len(i)==57113
    who=mat['random'][i,j]
    assert (who==mat['pool'][i,j,0]).all() and (who>=0).all() and (j!=who).all()
    ids=np.unique(np.r_[j,who])
    # Keep each source document in its original 32-row batch.
    ids=(np.unique(ids//BATCH)[:,None]*BATCH+np.arange(BATCH)).ravel()
    lookup=np.full(len(docs),-1)
    lookup[ids]=np.arange(len(ids))
    si,sj,sd=[torch.tensor(idx,device='cuda',dtype=torch.long) for idx in (i,lookup[j],lookup[who])]
    tt=STEPS[i]
    assert np.array_equal(docs[j,tt],docs[who,tt])
    # The original trace used fixed 32-row chunks. Pad the pilot to full chunks.
    ii=np.pad(ids,(0,(-len(ids))%BATCH),mode='edge')
    h,gate=trace(m,docs[ii],STEPS)
    target_h=h[si,sj];donor_h=h[si,sd]
    gt=gate[si,sj];gd=gate[si,sd]
    print('read eval inputs',len(j),len(ids),flush=True)
    nt=256 if pilot else 8192
    tr=trace(m,np.load(ROOT/'text/train.npy',mmap_mode='r')[:nt],STEPS)[0].flatten(0,1)
    print('read training states',len(tr),flush=True)
    torch.backends.cuda.matmul.allow_tf32=False
    cov=torch.cov(tr.double().T)
    pcs=torch.linalg.eigh(cov)[1].flip(1).T.float()
    del tr
    w=centered_router(m)
    b=m.intra_bias[-1]
    wr=m.intra_routers[-1].weight
    svd=torch.linalg.svd(w.double(),full_matrices=True).Vh.float()
    torch.save(dict(pca=pcs.cpu(),svd=svd.cpu(),router=w.cpu()),d/'axes.pt')
    lt=F.linear(target_h,wr);ld=F.linear(donor_h,wr)
    # _route_detailed() used TF32 on the source corpus; pin those exact choices in the controls.
    delta=cscore(lt-ld)
    raw_hit=(reconstruct_gate(ld,b)>0).eq(gd>0).float().mean()
    assert raw_hit>.998,float(raw_hit)
    ref=pm('actual')
    assert np.array_equal(ref['targets'][i,j],docs[j,tt+1])
    low=ref['low'][i,j];fresh=ref['fresh'][i,j]
    if not pilot:assert (low&fresh).sum()==10180
    np.savez(d/'rows.npz',index=i,doc=j,other=who,pos=tt,low=low,fresh=fresh,source=docs[j,tt],target=docs[j,tt+1],
        original=ref['loss'][i,j],foreign=pm('random')['loss'][i,j])
    def saveg(k,v):
        # Saving selected positions and their FP32 weights suffices for exact replay.
        assert v.shape==gt.shape and (v.ge(0)).all()
        val,idx=torch.topk(v,2,-1)
        assert torch.equal(torch.zeros_like(v).scatter(-1,idx,val),v)
        np.savez(d/(k+'.npz'),weights=val.cpu().numpy(),indices=idx.byte().cpu().numpy(),
                 overlap=((v>0)&(gt>0)).sum((1,2)).cpu().numpy(),
                 mse=(v-gt).square().sum((1,2)).cpu().numpy())
    saveg('recipient',gt);saveg('donor',gd)
    saveg('axisfull',reconstruct_gate(ld+delta,b));saveg('donorfp32',reconstruct_gate(ld,b))
    for name in BASES:
        basis={'axis':torch.eye(m.dim,device=w.device),'pca':pcs,'svd':svd}.get(name)
        if basis is None:
            sae=load_sae(name.replace('rot','sae'))
            basis=sae.decoder
        directions=basis@w.T
        data={}
        for start in range(0,len(i),1024):
            s=slice(start,start+1024)
            if name in ('axis','pca','svd'):
                val=(target_h[s]-donor_h[s])@basis.T
            else:
                val=dense_codes(sae,target_h[s])-dense_codes(sae,donor_h[s])
            atoms=directions
            if name.startswith('rot'):
                before=val@atoms
                val,atoms=rotate(val,atoms)
                torch.testing.assert_close(val@atoms,before,atol=1e-5,rtol=3e-5)
            terms=greedy(delta[s],val,atoms,4)
            terms['full']=val@atoms
            if name in ('axis','pca','svd'):
                torch.testing.assert_close(terms['full'],delta[s],atol=1.5e-5,rtol=4e-5)
            terms['amplitude']=val.gather(1,terms['indices'].clamp_min(0)).masked_fill(terms['indices']<0,0.)
            for k,v in terms.items():data.setdefault(k,[]).append(v)
        z={k:torch.cat(v) for k,v in data.items()}
        assert (z['gain']>=-5.e-4).all()
        np.savez(d/('edit_'+name+'.npz'),**{k:v.cpu().numpy() for k,v in z.items() if k not in ('full','updates')})
        for k in (1,4):
            saveg(name+str(k),reconstruct_gate(ld+z['updates'][:,:k].sum(1),b))
        if name.startswith('sae'):saveg(name+'full',reconstruct_gate(ld+z['full'],b))
        print(name,float(z['remaining'][:,-1].mean()),flush=True)
    seal(d,dict(windows=len(docs),n=len(j),pilot=pilot,checkpoint=src['weights'],original=float(raw_hit),
        files_from={p.name:sha(p/'manifest.json') for p in (LIB,FUNCTION,DOCS,ROOT/'text')},
        holdout=sha(DOCS/'eval.npy'),labels=CONTROLS+SETS,train_positions=nt*16))

