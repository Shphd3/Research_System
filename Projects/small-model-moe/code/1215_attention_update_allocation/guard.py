"""N9. Compare two independent gains vs one shared gain on frozen O increments.
Do not change the parameters or model selection from N3. Freeze all choices before opening the scoring panel.
"""
from pathlib import Path
from itertools import product
import os,math,time
import numpy as np,torch
from qwen import Model,qa_bank,query_rows,load_doc
from native import read,label
from ntp import token_groups
from serve import unit
from calibrate import Scaled
from word_eval import run
from local_write import PrefixWrite
from telemetry import write_json

ARMS=('dense','read','prefix','wordCal')
TIED=[(i/24.,i/24.)for i in range(25)]
SPLIT=list(product([0.,.125,.25,.5,1.],repeat=2))
assert len(TIED)==len(SPLIT)==25
def words(root,rank,dev):
    if dev:return load_doc(root,'sae_dev',128,3072+128*rank)
    t,d=load_doc(root,'fresh',16384)
    _,old=load_doc(root,'fresh',32,strata=True)
    skip=set(old.ravel().tolist())|set(np.load(root/'inputs/pc2_probe.npz')['doc'].ravel().tolist())|set(d[15360:].tolist())
    take=[j for j,v in enumerate(d)if v not in skip][-2048:][rank*512:(rank+1)*512]
    assert len(take)==512 and not set(d[take])&skip
    return t[take],d[take]
def grouped(bank,dev):
    result={}
    for tag in ['common','tail']:
        first=0 if dev or tag=='tail'else 8
        name=tag+('_fit'if dev else'_eval')
        q=[r for j in range(first,first+10)for k in range(2)for r in query_rows(bank,name,j,k)]
        assert len(q)==160 and len(set(row['group']for row in q))==40
        result[tag]=q
    return result
def data(m,root,bank,r,dev,small=False):
    t,ids=words(root,r,dev)
    items=grouped(bank,dev)
    arrays={'web':m.data(t[:8]if small else t)}
    for k,rows in items.items():
        arrays[k]=m.qa(rows[:8] if small else rows)
    masks={k:v.cpu().numpy()for k,v in token_groups(root,t,m.device).items()}
    return arrays,masks,dict(docs=ids.tolist(),panels={k:[x['group']for x in rows]for k,rows in items.items()})
def make(m,z,k,s,a):
    W=m.W
    if k=='dense':return unit(W+s*z['W'])
    if k=='read':return Scaled(W+s*z['W'],z['B'],z['gate'],2,a)
    return PrefixWrite(W,{**z,'W':s*z['W'],'B':a*z['B']})
def init(m,root,r):
    d=root/'repair-r8'/f'stream{r}'
    rates=read(d/'choice.json')['rates']
    states={}
    for k in ARMS:
        obj=torch.load(d/label(k,rates[k])/'final.pt',map_location=m.device,weights_only=True)
        assert obj['rank']==r and obj['arm']==k and obj['step']==256
        states[k]=obj['state']
    return states
def measure(m,layer,obs):
    return {k:run(m,layer,d)for k,d in obs.items()}
def reduce(x,origin):
    return {k:float(np.mean(v-origin[k]))for k,v in x.items()}
def choose(costs,domain,condition):
    possible=[]
    for s,a in domain:
        v=costs[s,a]
        if condition and max(v['common'],v['tail'])>.01:continue
        possible.append((v['web'],s+a,s,a))
    assert possible
    return min(possible)[2:]
def initial(m,obs):
    return measure(m,unit(m.W),obs)
@torch.no_grad()
def work(root,out,rank,stage):
    p=out/f'stream{rank}'
    p.mkdir()
    m=Model('o')
    states=init(m,root,rank)
    bank=qa_bank(root)
    inp,_,meta=data(m,root,bank,rank,True)
    dev=initial(m,inp)
    best={};allcost=[]
    for k in ARMS:
        costs={}
        for s,a in sorted(set(TIED+(SPLIT if k!='dense'else []))):
            vals=measure(m,make(m,states[k],k,s,a),inp)
            d=reduce(vals,dev)
            if s==a==0:
                assert max(abs(z)for z in d.values())<.0001
            costs[s,a]=d
            allcost.append(dict(k=k,s=s,a=a,**d))
        options={'tied':TIED}
        if k!='dense':options['split']=SPLIT
        best[k]={mode+'_'+policy:choose(costs,vec,policy=='guard')for mode,vec in options.items() for policy in ['web','guard']}
        print('calibrated',rank,k,best[k],flush=True)
    # Persist choices before disclosing ANY of the score data.
    write_json(p/'chosen.json',dict(rank=rank,selection=best,dev=meta,dev_table=allcost))
    del dev,inp
    selected=read(p/'chosen.json')['selection']
    test,masks,aud=data(m,root,bank,rank,False)
    assert not set(aud['docs'])&set(meta['docs'])
    base=initial(m,test)
    raw={'base_'+k:v for k,v in base.items()}
    runs=[]
    for k in ARMS:
        opts={**selected[k],'full':[1.,1.]}
        if k!='dense':opts.update(shared=[1.,0.],expert=[0.,1.])
        # Reuse an exactly identical setting without another evaluation.
        cache={}
        for mode,(s,a) in opts.items():
            if (s,a) not in cache:
                cache[s,a]=measure(m,make(m,states[k],k,s,a),test)
            vals=cache[s,a]
            code=k+'_'+mode
            raw.update({code+'_'+h:v for h,v in vals.items()})
            delta=reduce(vals,base)
            runs.append(dict(arm=k,mode=mode,s=s,a=a,**delta))
            print('score',rank,k,mode,s,a,delta['web'],flush=True)
    np.savez(p/'loss.npz',**raw)
    np.savez(p/'masks.npz',**masks)
    write_json(p/'results.json',dict(rank=rank,test=aud,runs=runs))
    return dict(calibration=len(allcost),scores=len(runs),test_targets=512*64,heldout_facts=160)
if __name__=='__main__':
    from attention_inputs import hide_unavailable_extensions
    hide_unavailable_extensions()
    root=Path(os.environ['ROOT'])
    bank=qa_bank(root)
    for flag in (True,False):
        print('groups',flag,{k:len(v) for k,v in grouped(bank,flag).items()})
    docs=[set(words(root,r,False)[1])for r in range(4)]
    assert len(set.union(*docs))==2048
    print('document check ok')
    m=Model('o',device='cpu');v=init(m,root,0)
    inputs,_,_=data(m,root,bank,0,True,True)
    base=initial(m,inputs)
    for k in ARMS:
        a=reduce(measure(m,make(m,v[k],k,0.,0.),inputs),base)
        assert max(map(abs,a.values()))<.0001
        b=reduce(measure(m,make(m,v[k],k,.25,1.),inputs),base)
        assert np.isfinite(list(b.values())).all()
        print('finite',k,flush=True)
