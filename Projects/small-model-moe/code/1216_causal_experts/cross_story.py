"""Readout causality. The donor's question changes only how to transform the receiver's recorded tool."""
from util import *
from real_results import verify,dump
from badge_audit import reverse_query
from measure import datasets
from confirm import restore
import sys,torch

def match(ref,other,drop,alt):
    """Match by source order, never by model outputs."""
    x,_,m=ref
    y,_,n=drop
    x,m,y,n,alt=(v.cpu().numpy() for v in (x,m,y,n,alt))
    a=np.arange(len(x));b=np.arange(len(y))
    iname=x[a,6+6*m[:,2]]
    dname=y[b,6+6*n[:,2]];dtool=y[b,9+6*n[:,2]]
    target=alt if other else x[:,34]
    query=3-m[:,0] if other else m[:,0]
    chosen=np.full(len(x),-1,dtype=int)
    # All inputs are integer IDs. Use only DEV donors with a different anomalous profession,
    # an anomalous tool absent from the receiver's story and a different gold label.
    for j in np.flatnonzero(n[:,0]):
        ok=(m[:,0]>0)&(n[j,0]==query)&(iname!=dname[j])&(target!=y[j,34])
        ok&=(x[:,9:28:6]!=dtool[j]).all(1)
        chosen[(chosen<0)&ok]=int(j)
        if (chosen[m[:,0]>0]>=0).all():break
    assert (chosen[m[:,0]>0]>=0).all()
    chosen[m[:,0]==0]=0
    return torch.tensor(chosen,device=ref[0].device,dtype=torch.long)

@torch.inference_mode()
def forward(m,pack,donors=None):
    chunks=[]
    x=pack[0]
    for start in range(0,len(x),128):
        z=x[start:start+128,:-1]
        y=x[start:start+128,34]
        captured=[]
        hook=m.lm_head.register_forward_hook(lambda mod,args,v:captured.append(v.float()))
        try:
            with torch.autocast('cuda',torch.bfloat16):
                base,revised,s=m.traces(z)
        finally:hook.remove()
        assert len(captured)==1
        r=s['r'][:,33]
        n=len(z)
        mass=r[:,1:].sum(-1,keepdim=True)
        idx=torch.arange(n,device=z.device)
        pos=torch.full_like(y,33)
        def predict(route):
            ra=s['r'].clone()
            ra[:,33]=route
            with torch.autocast('cuda',torch.bfloat16):
                new=m.revise(captured[0],s['u'],ra).log_softmax(-1)
            if route is r:assert torch.equal(new[:,33],revised[0][:,33])
            dist=m.distribution((new,*base[1:]),z,pos)[:,0]
            return dist.argmax(1),dist[idx,y]
        rec={'gate':r,'raw':predict(r)[0]}
        for j in range(r.shape[1]-1):
            route=torch.zeros_like(r);route[:,0]=r[:,0];route[:,1+j]=mass[:,0]
            rec['pred'+str(j)],rec['goldp'+str(j)]=predict(route)
        if donors is not None:
            for name,values in donors.items():
                d=values[start:start+n,1:]
                route=torch.cat([r[:,:1],mass*(d/d.sum(-1,keepdim=True))],1)
                torch.testing.assert_close(route[:,1:].sum(-1),mass[:,0],atol=2.e-7,rtol=1.e-6)
                rec[name],_=predict(route)
                if r.shape[1]==2:assert torch.equal(rec[name],rec['raw'])
        chunks.append(rec)
    return {k:torch.cat([c[k] for c in chunks]) for k in chunks[0]}

def analyze(tag,w,arm,save_at):
    root=ROOT/(tag+'_w'+str(w))
    data=ROOT/('corpus_badge'+str(w))
    audit=ROOT/(root.name+'_eval_badge')
    for f in [data,root,audit]:verify(f)
    run=f's{w+2000}_'+arm
    m=restore(root/run)
    assert json.load(open(root/run/'config.json'))['data']==data.name
    dev=datasets(data.name,'dev','cuda')
    ev=datasets(data.name,'eval','cuda')
    candidate=forward(m,dev)
    heads=candidate['gate'].size(1)-1
    rankings=[]
    for q in [1,2]:
        which=dev[2][:,0]==q
        rankings.append(torch.stack([candidate['goldp'+str(j)][which].mean() for j in range(heads)]))
    selected=[int(k.argmax()) for k in rankings]
    alt=reverse_query(ev[0],ev[2],data)[:,34]
    recipient=ev[0][:,34]
    ids={k:match(ev,v,dev,alt) for k,v in [('same',False),('other',True)]}
    aligned={k:candidate['gate'][ix] for k,ix in ids.items()}
    verdict=forward(m,ev,aligned)
    pref=np.load(audit/(run+'_factors.npz'))
    assert np.array_equal(verdict['raw'].cpu().numpy(),pref['raw'])
    assert np.array_equal(verdict['gate'].cpu().numpy(),pref['read_values'])
    state=dict(raw=verdict['raw'],alt=alt,gold=recipient,task=ev[2][:,0],selected=torch.tensor(selected),dev_rank=torch.stack(rankings))
    result=dict(world=w,arm=arm,badge_head=selected[0]+1,flag_head=selected[1]+1)
    def pair(mask,h):
        assert torch.equal(mask[::2],mask[1::2])
        return h[mask].reshape(-1,2).all(1).double().mean().item()
    odd=ev[2][:,0]>0
    result.update(n=int(odd.sum().item()),baseline=pair(odd,recipient==verdict['raw']))
    for name,ans in [('same',recipient),('other',alt)]:
        pred=verdict[name];label=dev[0][ids[name],34]
        assert not (ans[odd]==label[odd]).any()
        result[name]=pair(odd,pred==ans)
        result[name+'_literal']=(label[odd]==pred[odd]).double().mean().item()
        state.update({name:pred,name+'_label':label,name+'_idx':ids[name]})
    for i,q in enumerate(['badge','flag']):
        mask=ev[2][:,0]==(i+1)
        for k,h in zip(['own','cross'],[selected[i],selected[1-i]]):
            v=verdict['pred'+str(h)]
            result[q+'_'+k]=pair(mask,v==recipient)
            result[q+'_'+k+'_hit']=(v[mask]==recipient[mask]).double().mean().item()
            result[q+'_'+k+'_other']=pair(mask,v==alt)
    np.savez(save_at/(run+'.npz'),**{k:v.cpu().numpy() for k,v in state.items()})
    return result
def main(tag,worlds,arms):
    torch.backends.cudnn.deterministic=True
    dst=ROOT/(tag+'_donors_'+worlds.replace(',','_'));dst.mkdir()
    shutil.copy(HERE/'cross_story.py',dst/'cross_story.py')
    rows=[]
    for w in map(int,worlds.split(',')):
        for a in arms:
            rec=analyze(tag,w,a,dst)
            rows.append(rec);print(w,a,rec['baseline'],rec['same'],rec['other'],rec['badge_own'],rec['flag_own'])
    dump(dst/'scores.csv',rows)
    seal(dst,dict(tag=tag,worlds=worlds,arms=arms))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],sys.argv[3:])

