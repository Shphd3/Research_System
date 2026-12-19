"""Fit sparse dictionaries on frozen document states and choose coactive features only on DEV."""
from util import *
from real_results import verify,dump
from sae_fit import fit,check
from topk_sae import TopKSAE
from confirm import restore
import torch,sys

ARM='risk_all_10_study_select_4_128_gridpast1'
SEEDS=(2731,2732)
SAES=(61,62)
SHAPE=dict(width=1024,k=16)
BASE=ROOT/'remote/r12/results/train'

@torch.no_grad()
def capture(m,rows,batch=32):
    out=[]
    for off in range(0,len(rows),batch):
        x=torch.as_tensor(rows[off:off+batch,:-1].astype(np.int64),device='cuda')
        with torch.autocast('cuda',torch.bfloat16):
            u=m.traces(x)[2]['u']
        out.append(u.detach())
    x=torch.cat(out).flatten(0,1)
    assert x.shape==(len(rows)*(rows.shape[-1]-1),m.study_dim)
    return x

@torch.no_grad()
def rates(a,x,span=256):
    n=x.shape[0]
    assert n%span==0
    annual=torch.zeros(a.width,a.width,device=x.device,dtype=torch.float)
    docs=torch.zeros(a.width,device=x.device,dtype=torch.long)
    for bx in x.split(8192):
        i,v=a.encode(bx)
        hot=x.new_zeros(len(bx),a.width).scatter_(1,i,(v>0).float())
        annual.addmm_(hot.T,hot)
        docs+=hot.unflatten(0,(-1,span)).bool().any(1).sum(0)
    return annual.cpu().numpy().astype(np.int64),docs.cpu().numpy()

def choose(c,docs,n):
    nactive=c.diagonal().astype(float)
    freq=nactive/n
    parents=(freq>=.03)&(freq<=.5)
    kids=np.flatnonzero((freq>=.001)&(freq<=.02)&(docs>=100))
    chosen=[]
    for j in kids:
        valid=parents&(nactive>=4*nactive[j])
        if not valid.any():continue
        prob=c[j]/nactive[j]
        p=int(np.argmax(np.where(valid,prob-freq,-np.inf)))
        chosen.append(dict(child=int(j),parent=p,child_docs=int(docs[j]),child_rate=freq[j],
                    parent_rate=freq[p],conditional=prob[p],gain=prob[p]-freq[p],
                    strict=bool(prob[p]>=.70 and prob[p]>=2*freq[p])))
    chosen=sorted(chosen,key=lambda r:(-r['gain'],r['child']))
    return chosen

def load_one(folder):
    q=torch.load(folder/'fit/final.pt',map_location='cpu',weights_only=False)
    assert sha(folder/'fit/final.pt')==json.load(open(folder/'fit/metrics.json'))['checkpoint']
    m=TopKSAE(**q['config']['shape'])
    m.load_state_dict(q['model'])
    return m.cuda().eval().requires_grad_(False)

def make(tag):
    train=ROOT/'text'
    out=ROOT/tag
    out.mkdir()
    verify(train)
    assert json.load(open(BASE.parent.parent/'execution_certificate.json'))['job']['state']=='SUCCEEDED'
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    for file in ('sae_real.py','sae_fit.py','topk_sae.py'):
        shutil.copy(HERE/file,out)
    doc=np.load(train/'train.npy',mmap_mode='r')[:8192]
    dev=np.load(train/'dev.npy')
    assert len(dev)==4096
    table=[]
    for lm in SEEDS:
        path=BASE/f's{lm}_{ARM}'
        model=restore(path)
        x=capture(model,doc)
        y=capture(model,dev)
        assert x.shape==(2097152,128)
        for s in SAES:
            p=out/f'l{lm}s{s}';p.mkdir()
            record=dict(train=sha(train/'manifest.json'),model=sha(path/'final.pt'),lm_seed=lm,model_path=str(path),
                        hook='traces.u before multiplication by output group gains',partition='train first 8192 blocks',gpu=torch.cuda.get_device_name())
            args=dict(seed=s,**SHAPE,epochs=3,batch=2048,lr=.002,provenance=record)
            fit(x,p/'smoke',smoke=True,**args)
            a=fit(x,p/'fit',**args)
            status,f,mass=check(a,y)
            c,d=rates(a,y)
            assert np.array_equal(c.diagonal(),f.cpu().numpy())
            np.savez(p/'dev.npz',coactive=c,docs=d,amount=mass.cpu().numpy())
            ids=choose(c,d,len(y))
            save(p/'selection.json',ids)
            row=dict(lm=lm,seed=s,**status,parents=int(((f>=.03*len(y))&(f<=.5*len(y))).sum()),
                     candidates=len(ids),strict=sum(t['strict'] for t in ids))
            print(row,flush=True)
            table.append(row)
            saved=load_one(p)
            assert all(torch.equal(sv,saved.state_dict()[k]) for k,sv in a.state_dict().items())
        del model,x,y
    dump(out/'summary.csv',table)
    seal(out,dict(arm=ARM,stage='R12',selection='DEV only',kernel='TopKSAE reconstruction, no token targets'))

if __name__=='__main__':make(sys.argv[1])

