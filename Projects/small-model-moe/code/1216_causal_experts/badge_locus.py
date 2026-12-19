"""Training-free localization of low exposure failures. Ground truth is used only in this audit."""
import sys
import torch
import torch.nn.functional as F
from util import *
from measure import datasets
from confirm import restore
from real_results import verify,dump
from data_badge import VOCAB,TOOLS,PROFESSION_SPECS
from salient import _RMS_EPS

def rms(x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+_RMS_EPS)

def targets(pack):
    data,_,meta=pack
    take=meta[:,0]>0
    data,meta=data[take],meta[take]
    assert (meta[::2,0]==meta[1::2,0]).all()
    # Construct evaluation labels without consulting the tools-to-answer mapping.
    owners=torch.full((len(VOCAB),),-1,dtype=torch.long,device=data.device)
    for name,items in PROFESSION_SPECS:
        for key in items:owners[VOCAB.index(key)]=VOCAB.index(name)
    slots=torch.arange(9,28,6,device=data.device)
    violated=owners[data[:,slots]]!=data[:,slots-3]
    assert violated.sum(1).eq(1).all() and violated.long().argmax(1).eq(meta[:,2]).all()
    key=data.gather(1,(9+6*meta[:,2:3].long()))[:,0]
    assert (key[::2]!=key[1::2]).all()
    assert torch.equal(data[:,31]==VOCAB.index('badge'),meta[:,0]==1)
    return data,meta.long(),key

def compute(m,seq,meta,tool,full):
    x=seq[:,:34]
    q=meta[:,0];odd=meta[:,2];distract=meta[:,3]
    n=len(x);ar=torch.arange(n,device=x.device);pos=9+odd*6
    p,rev,diag=m.traces(x)
    u=diag['u'][:,-1]
    r=diag['r'][:,-1]
    g=diag.get('gain')
    tab=m.study_u if g is not None else m.salient_u
    columns=F.embedding(x,tab)
    out=dict(query=q,tool=tool,answer=seq[:,34],state=u,before=diag['u'][:,30],atom=columns[ar,pos])
    if not full:return out
    # Reconstruct every weighted innovation from the original vocabulary distribution.
    vec=columns.clone()
    vec[:,1:]-=p[0][:,:-1].exp()@tab
    w=diag.get('weight')
    if w is None:
        w=diag['gamma'].clone();w[:,1:]*=diag['strength']
    D=vec*w[...,None]
    if 'D' in diag:torch.testing.assert_close(D,diag['D'])
    S=D.cumsum(1)[:,-1]
    torch.testing.assert_close(rms(S),u)
    slot=torch.arange(9,28,6,device=x.device)
    out.update(odd=odd,amp=w[:,slot],norm=D[:,slot].norm(dim=-1),gamma=diag['gamma'][:,slot])
    # Hold the original hidden state, routing weights and pointer probabilities fixed.
    gate=p[1][:,-1];attn=p[2][:,:,-1]
    ptr=torch.zeros_like(p[0][:,-1]).scatter_add(-1,x,(gate[:,1:,None]*attn).sum(1))
    def prob(v):
        z=p[0][:,-1]
        if g is None:logits=m.revise(z,v,r)
        else:logits=z+m.correction(v,r,g[:,-1])[0]@tab.T
        return gate[:,:1]*logits.softmax(-1)+ptr
    a=m.distribution(rev,x,torch.full((n,),33,device=x.device,dtype=torch.long))[:,0]
    torch.testing.assert_close(a,prob(u),rtol=5.e-5,atol=8.e-6)
    total=w[:,slot].sum(1,keepdim=True)
    rest=S-D[:,slot].sum(1)
    for label,P in [('raw',a),('omit',prob(rms(S-D[ar,pos]))),
                    ('give',prob(rms(rest+total*vec[ar,pos]))),
                    ('other',prob(rms(rest+total*vec[ar,9+6*distract])))]:
        out[label]=P.argmax(-1)
        out[label+'_nll']=-P[ar,seq[:,34]].clamp_min(1.e-30).log()
    return out

def centroid(dev,held,field,other):
    # Train class means on DEV and test either the same question or the opposite one on EVAL.
    ids=dev['tool'].unique()
    assert len(ids)==len(TOOLS)==32
    result=torch.empty_like(held['tool'])
    for q in [1,2]:
        rows=dev['query']==(3-q if other else q)
        classes=(dev['tool'][rows,None]==ids[None]).float()
        assert (classes.sum(0)>0).all()
        centers=classes.T@dev[field][rows]/classes.sum(0)[:,None]
        e=held['query']==q
        result[e]=ids[(F.normalize(held[field][e])@F.normalize(centers).T).argmax(1)]
    return result

@torch.no_grad()
def audit(m,dev,held):
    info={}
    a=[]
    for split,inp in enumerate((dev,held)):
        parts=[compute(m,*b,split==1) for b in zip(*(t.split(128) for t in inp))]
        a.append({k:torch.cat([r[k] for r in parts]) for k in parts[0]})
    train,test=a
    for field in ['state','before','atom']:
        for opposite in [False,True]:
            k=field+('_cross' if opposite else '_within')
            test[k]=centroid(train,test,field,opposite)
            hit=test[k].eq(test['tool'])
            info[k]=hit.double().mean().item()
            info[k+'_pair']=hit.view(-1,2).all(-1).double().mean().item()
    for k in ['amp','norm','gamma']:
        top=test[k].max(1,keepdim=True).values
        found=test[k]==top
        info[k]=((found.gather(1,test['odd'][:,None])[:,0]).double()/found.sum(1)).mean().item()
        info[k+'_ties']=(found.sum(1)>1).double().mean().item()
        info[k+'_special']=test[k].gather(1,test['odd'][:,None]).mean().item()
        info[k+'_ordinary']=(test[k].sum(1).mean().item()-info[k+'_special'])/3
    for k in ['raw','give','other','omit']:
        info[k]=test[k].eq(test['answer']).view(-1,2).all(-1).double().mean().item()
        info[k+'_nll']=test[k+'_nll'].mean().item()
    info['pairs']=len(test['answer'])//2
    info['final_a']=float((m.feature_write_a if hasattr(m,'feature_write_a') else m.query_write_a).item())
    return info,{k:v.cpu().numpy() for k,v in test.items() if k not in ('state','before','atom')}

def run(dest,stages,arms):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    out=ROOT/dest;out.mkdir()
    for f in ['badge_locus.py','measure.py','confirm.py']:shutil.copy(HERE/f,out)
    scores=[];sources={}
    for stage in stages:
        verify(ROOT/stage)
        ref=None
        for name in arms:
            path,=(ROOT/stage).glob('s[0-9]*_'+name)
            cfg=json.load(open(path/'config.json'))
            assert cfg['arch']['arm']==name
            if ref is None:
                ref=cfg['data'];verify(ROOT/ref)
                dev,held=[targets(datasets(ref,s,'cuda')) for s in ['dev','eval']]
                sources[stage]=dict(run=sha(ROOT/stage/'manifest.json'),data=sha(ROOT/ref/'manifest.json'))
            assert cfg['data']==ref
            m=restore(path)
            rec,arr=audit(m,dev,held)
            scores.append(dict(stage=stage,arm=name,**rec))
            np.savez_compressed(out/(stage+'_'+name+'.npz'),**arr)
            print(stage,name,*[round(rec[k],4) for k in ['final_a','amp','norm','state_cross','before_cross','raw','give','other','omit']],flush=True)
    dump(out/'scores.csv',scores);seal(out,dict(sources=sources,stages=stages,arms=arms))
if __name__=='__main__':run(sys.argv[1],sys.argv[2].split(','),sys.argv[3:])

