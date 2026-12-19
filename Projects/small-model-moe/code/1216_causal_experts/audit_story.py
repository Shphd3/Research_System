"""Frozen attribution of paired answers and record word losses. No gradient updates."""
from util import *
from expert import Predictor
from measure import evaluate,datasets
import torch
import data_story as ds

def load_model(path,device='cuda'):
    s=torch.load(path,map_location='cpu',weights_only=False)
    m=Predictor(**s['config']['arch'])
    m.load_state_dict(s['model']);m.trusted_inputs=True
    return m.to(device).eval()

def random_pairs(n,device='cuda',seed=117813):
    def iid(rng,q,p,excluded):
        a=rng.choice(len(ds.NAMES),4,replace=False).tolist()
        b=rng.choice([i for i in range(len(ds.ITEMS)) if i!=excluded],4,replace=False).tolist()
        return a,b
    old=ds._sample_eval_records
    ds._sample_eval_records=iid
    try:
        x,meta,_=ds._generate_paired_split(n,ds._max_story_tokens(),ds.build_vocab()[1],np.random.default_rng(seed),forbidden=set())
    finally:ds._sample_eval_records=old
    return torch.tensor(x.astype('int64'),device=device),None,torch.tensor(meta,device=device)

@torch.no_grad()
def attribute(m,pack):
    data,_,meta=pack
    loss=[]
    for row in data.split(128):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss.append(m(row[:,:-1],row[:,1:]))
    loss=torch.cat(loss).cpu().numpy()
    N,T=loss.shape
    i=np.arange(1,T+1)[None,:]
    pos=meta[:,1,None].cpu().numpy()
    x=data[:,1:].cpu().numpy()
    hit=(i==pos)
    name=np.broadcast_to(np.isin(i,[6,11,16,21]),x.shape)
    item=np.broadcast_to(np.isin(i,[9,14,19,24]),x.shape)
    info={}
    for k,v in [('ans',hit),('item',item),('name',name),('rest',(x!=0)&~hit&~item&~name),('all',x!=0)]:
        info[k]=dict(n=int(v.sum()),loss=float(loss[v].mean(dtype='float64')),contribution=float(loss[v].sum(dtype='float64')/(x!=0).sum()))
    return info

if __name__=='__main__':
    out=ROOT/'story_dev_audit'
    out.mkdir()
    dev=datasets('story','dev','cuda')
    iid=random_pairs(4096)
    np.savez(out/'random.npz',data=iid[0].cpu().numpy(),meta=iid[2].cpu().numpy())
    shutil.copy(HERE/'audit_story.py',out/'audit_story.py')
    all_results={}
    for s,a in [('s1','dense'),('s1','one'),('s1','four'),('s2b','grid1'),('s2b','grid'),('s2b','gridgate')]:
        m=load_model(ROOT/s/('s1701_'+a)/'final.pt')
        r={'dev':attribute(m,dev),'iid':attribute(m,iid),'paired_iid':evaluate(m,iid,128)}
        if m.grid:
            r['without_grid']=evaluate(m,dev,128,['grid'])
            r['weights']=(16*m.offsets[:,0]).detach().cpu().tolist()
        print(a,*[round(r['dev'][k]['contribution'],4) for k in ('ans','item','name','rest','all')],round(r['iid']['all']['loss'],4),round(r['paired_iid']['macro_pair'],4),r.get('without_grid',{}).get('macro_pair'))
        all_results[a]=r
    save(out/'audit.json',all_results)
    seal(out,dict(kind='dev_audit'))
