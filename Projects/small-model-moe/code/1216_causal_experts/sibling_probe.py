"""After training, diagnose the second decision on held-out Nested documents."""
from __future__ import annotations

import sys
import torch
from util import ROOT,HERE,save,seal,sha,json,np,shutil
from real_results import dump,verify
from alias_audit import panel
from measure import datasets
from confirm import restore
from operator_memory import _OPERATOR_SCALE


@torch.no_grad()
def replay(m,pack,idx,plan):
    key=torch.as_tensor(idx,device='cuda')
    x=pack[0][key,:-1]
    t=33
    y0=pack[0][key,t+1]
    other=plan['sibling'][idx]
    y1=pack[0][other,t+1]
    assert (y0!=y1).all()
    assert not ((x[:,:t+1]==y0[:,None])|(x[:,:t+1]==y1[:,None])).any()
    loc=torch.full_like(y0,t)
    records=[]
    h=m.lm_head.register_forward_hook(lambda layer,args,o:records.append(o.float()))
    try:
        with torch.autocast('cuda',torch.bfloat16):
            common,pred,state=m.traces(x)
    finally:
        h.remove()
    assert len(records)==1
    z=records[0]
    d=state['r'][:,t]
    c=d[:,1:].sum(-1,keepdim=True)
    assert c.min()>0.
    q=d[:,1:]/c
    lookup=np.full(len(plan['mask']),-1,dtype=int)
    lookup[idx]=np.arange(len(idx))
    def select(k):
        j=lookup[plan[k][idx]]
        assert j.min()>=0
        return q[j]
    own=select('own')
    sib=select('sibling')
    mid=.5*(own+sib)
    out=dict(row=key,answer=y0,alternative=y1,c=c[:,0],q=q,own=own,sib=sib)
    def record(name,parts):
        p=m.distribution(parts,x,loc)[:,0]
        assert (p.gather(1,y0[:,None]).min()>0) and (p.gather(1,y1[:,None]).min()>0)
        margin=p.gather(1,y0[:,None]).log()-p.gather(1,y1[:,None]).log()
        out[name]=p.argmax(-1)
        out['margin_'+name]=margin[:,0]
    record('raw',pred)
    for name,coef in [('same',own),('other',sib),('pooled',mid),('amplified',mid+4*(own-mid))]:
        r=state['r'].clone()
        r[:,t,1:]=c*coef
        with torch.autocast('cuda',torch.bfloat16):
            revised=m.revise(z,state['u'],r)
        record(name,(revised.log_softmax(-1),*common[1:]))
    # At t neither candidate can be copied. Their log-odds therefore differ
    # by exactly the vocabulary logit contrast before rounding.
    torch.backends.cuda.matmul.allow_tf32=False
    try:
        u=state['u'][:,t].float()
        a=m.operator_a.float()
        assert a.size(0)==4
        delta=m.salient_u[y0].float()-m.salient_u[y1].float()
        coef=_OPERATOR_SCALE*c*torch.einsum('bi,eij,bj->be',u,a,delta)
        coef=coef-coef.mean(-1,keepdim=True)
        direction=own-sib
        dq=direction.norm(dim=-1)
        da=coef.norm(dim=-1)
        step=(coef*direction).sum(-1)
        facing=step/(dq*da).clamp_min(1.e-16)
        assert facing.abs().max()<=1.0001
        independent=[]
        for alt in (own,sib):
            r=d.clone()
            r[:,1:]=c*alt
            result=m.revise(z[:,t].float(),u,r)
            independent.append((result.gather(1,y0[:,None])-result.gather(1,y1[:,None]))[:,0])
        torch.testing.assert_close(independent[0]-independent[1],step,atol=7.e-5,rtol=1.e-4)
    finally:
        torch.backends.cuda.matmul.allow_tf32=True
    out.update(query_gap=dq,reader_gap=da,cosine=facing,fp32_step=step,step=out['margin_same']-out['margin_other'])
    return {k:v.cpu().numpy() for k,v in out.items()}


def report(data,idx):
    mask=data['task']==idx
    assert mask.sum()==(256 if idx==1 else 768) and np.array_equal(mask[::2],mask[1::2])
    out=dict(task='head' if idx==1 else 'tail',pairs=int(mask.sum()//2))
    for name in ['raw','same','other','pooled','amplified']:
        ok=(data[name]==data['answer'])[mask]
        out[name]=float(ok.reshape(-1,2).all(1).mean())
        out[name+'_margin']=float(data['margin_'+name][mask].mean())
    out['transfer']=float((data['other']==data['alternative'])[mask].reshape(-1,2).all(1).mean())
    for n in ['step','fp32_step','c','query_gap','reader_gap','cosine']:
        out[n]=float(data[n][mask].mean())
        out[n+'_median']=float(np.median(data[n][mask]))
    out['positive']=float((data['step'][mask]>0.).mean())
    out['fp32_positive']=float((data['fp32_step'][mask]>0.).mean())
    d1=((data['q']-data['own'])**2).sum(-1)
    d2=((data['q']-data['sib'])**2).sum(-1)
    out['aligned']=float((d1[mask]<d2[mask]).mean())
    return out


def run(dest,cases):
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    dest=ROOT/dest
    dest.mkdir()
    rows=[]
    evidence=[]
    for w in [101,102]:
        source=ROOT/('corpus_alias_nested'+str(w))
        verify(source)
        pack=datasets(source.name,'dev','cuda')
        plan=panel(pack,json.load(open(source/'truth.json')),'nested')
        ids=np.nonzero(plan['special'])[0]
        assert len(ids)==1024 and np.all(ids.reshape(-1,32)%32==np.arange(32))
        for case in cases:
            stage,j=case.split('.')
            spec=HERE/'recipes'/(stage+'.json')
            arm=sum(json.load(open(spec))['queues'],[])[int(j)]
            path=ROOT/(stage+'_nested'+str(w))/f's{2000+w}_{arm}'
            meta=json.load(open(path/'metrics.json'))
            assert meta['model']['arm']==arm and meta['seed']==2000+w
            config=json.load(open(path/'config.json'))
            assert config['dataset_sha256']==sha(source/'manifest.json')
            assert meta['budget']==meta['checkpoint']['tokens']==65536*35*config['epochs']
            model=restore(path).requires_grad_(False)
            rec=[replay(model,pack,p,plan) for p in ids.reshape(-1,64)]
            data={k:np.concatenate([r[k] for r in rec]) for k in rec[0]}
            data['task']=plan['mask'][ids]
            with np.load(path/'dev.npz') as prev:
                assert np.array_equal(prev['answer'][ids],data['answer'])
                assert np.array_equal(prev['pred'][ids],data['raw'])
            name=f'{case}_{w}'
            np.savez(dest/(name+'.npz'),**data)
            evidence.append(dict(name=name,model=arm,path=str(path),dataset=sha(source/'manifest.json'),
                              recipe=sha(spec),checkpoint=meta['checkpoint']['sha256'],dev=sha(path/'dev.npz')))
            for task in [1,2]:
                r=report(data,task)
                rows.append(dict(name=name,world=w,case=case,epochs=config['epochs'],**r))
                print(name,task,*[round(r[k],4) for k in ('raw','same','transfer','amplified','positive','query_gap','reader_gap','cosine')],flush=True)
    dump(dest/'scores.csv',rows)
    save(dest/'evidence.json',evidence)
    shutil.copy(__file__,dest)
    seal(dest,dict(split='dev',cases=cases,count=len(rows)))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])

