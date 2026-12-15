"""Post-registered rank sensitivity for the N1 operators. No held-out retuning."""
import os,time,math
from pathlib import Path
import torch
import numpy as np
from ntp import run,token_groups,evaluate,label
from qwen import Model,load_doc,qa_bank,query_rows,portion
from telemetry import write_json,save_state,check_events
from split import basis,sub,DEFS
from real import load_bases
from collapse import read
RANKS=[32,85,171]
def prepare(root,m,out):
    base=root/'rep-r2'
    U,_,V=basis(m.W)
    source=torch.load(base/'basis_o.pt',weights_only=True,map_location='cpu')
    z=np.load(base/'profiles_o.npz')
    selections={}
    info={}
    for k in DEFS:
        idx=np.argsort(-z[k],kind='stable')
        assert np.array_equal(idx[:8],source[k]['indices'].numpy())
        u,v=sub(U,V,torch.as_tensor(idx[:8].copy(),device=m.device))
        checks=[]
        for key,a in [('u',u),('v',v)]:
            score=torch.linalg.svdvals(a.T@source[k][key].to(m.device)).min()
            assert score>.999
            checks.append(float(score))
        info[k]=dict(top8=idx[:8].tolist(),agreement=checks,all=idx[:max(RANKS)].tolist())
        selections[k]=torch.as_tensor(idx.copy(),device=m.device)
    write_json(out/'verify.json',info)
    return {r:{k:sub(U,V,selections[k][:r])for k in DEFS}for r in RANKS}
def work(root,out,rank,stage):
    p=out/f'stream{rank}'
    p.mkdir()
    t=time.monotonic()
    ref=root/'ntp-r3'/f'stream{rank}'
    meta=read(ref/'manifest.json')
    lr=read(ref/'choice.json')['selected']['split']
    assert lr==.3
    m=Model('o')
    native=m.verify(load_doc(root,'sae_dev',2)[0])
    dirs=prepare(root,m,p)
    save_state(p/'bases.pt',{str(r):v for r,v in dirs.items()})
    ids,docs=load_doc(root,'build',1024,2048+rank*1024)
    val,vdoc=load_doc(root,'replicate',128,128*rank)
    assert docs.tolist()==meta['train'] and vdoc.tolist()==meta['validation']
    tiny=m.data(load_doc(root,'sae_dev',32,2100)[0])
    mini=portion(tiny,0,8)
    run(m,dirs[171],tiny,mini,None,{'all':torch.ones_like(mini['y'],dtype=torch.bool)},('split','F','learn',.3),p/'smoke',rank,True)
    check_events(p/'smoke',4,4*512)
    tr=m.data(ids)
    test=m.data(val)
    mask=token_groups(root,val,m.device)
    bank=qa_bank(root)
    panels={f'{key}_o{o}':m.qa(query_rows(bank,key,rank+4,o))for key in ('common_eval','tail_eval')for o in [0,1]}
    start,initial=evaluate(m,test,None,None,mask,panels)
    err=float(np.max(np.abs(initial-np.load(ref/'start.npy'))))
    assert err<.0001,err
    cases=[(r,d,method)for r in RANKS for d in DEFS for method in ['a0','equal','learn']]
    cases=[cases[i]for i in np.random.default_rng(1530+rank).permutation(len(cases))]
    write_json(p/'manifest.json',dict(reference=str(ref),order=cases,lr=lr,origin_err=err,train=meta['train'],validation=meta['validation'],start=start,native=native))
    for j,(r,d,mode) in enumerate(cases):
        plan=('split',d,mode,lr)
        f=p/f'r{r}'/label(plan)
        z=run(m,dirs[r],tr,test,panels,mask,plan,f,rank)
        assert z['tokens']==65536
        if j==0:check_events(f,128,65536)
        print(rank,j+1,len(cases),r,d,mode,z['hist'][-1]['all'],round(time.monotonic()-t,2))
    return dict(cases=len(cases),tokens=65536,err=err)
