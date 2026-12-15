"""Continue the interrupted native stage. Reference all 75 complete cells immutably, train only the missing 9."""
import os,time
from pathlib import Path
import torch,numpy as np
from native import read,label,select,train,Model,load_doc,pick_inputs,token_groups,qa_bank,query_rows,evaluate
from telemetry import write_json,check_events
from collapse import sparse
from split import delta,dense_gates
def qualify(rank,dev):
    torch.manual_seed(121500+rank)
    s=torch.tensor([[109.1,1.,0.,-1.],[.4,.5,.6,.3],[-2.,110.,0.,1.]],device=dev)
    p=dense_gates(s).view(1,3,4)
    assert ((p>0).sum(-1)==1).sum()==2
    x=torch.randn(1,3,8,device=dev);D=torch.randn(4,32,8,device=dev)
    err=float((sparse(x,p,D)-delta(x,D,p)).abs().max())
    assert err<.0001
    return err
def work(root,out,rank,stage):
    e=qualify(rank,'cuda')
    folder=root/'large-r6'/f'stream{rank}'
    q=out/f'stream{rank}';q.mkdir()
    manifest=read(folder/'manifest.json')
    rates=read(folder/'choice.json')['rates']
    assert rates==dict(manifest['plans'])
    reused=[];missing=[]
    for k in ('directions.pt','start.npy','mask.npz','choice.json','manifest.json'):
        assert (folder/k).stat().st_size>0
        (q/k).symlink_to(folder/k)
    for k,r in manifest['plans']:
        key=label(k,r)
        if (folder/key/'result.json').exists():
            z=read(folder/key/'result.json')
            assert z['tokens']==131072 and z['steps']==256 and z['lr']==r
            assert (folder/key/'final.pt').stat().st_size and (folder/key/'eval.npy').stat().st_size
            (q/key).symlink_to(folder/key,target_is_directory=True)
            reused.append(key)
        else:missing.append((k,r))
    assert len(reused)==(12 if rank==1 else 21)
    report={'previous':str(folder),'reused':reused,'retry':missing,'qualification':e,'comparison':{}}
    if missing:
        best,_=select(root/'largedev-r6')
        assert best==rates
        m=Model('o')
        m.verify(load_doc(root,'sae_dev',2)[0])
        ids,docs,valid,vd=pick_inputs(root,rank,False)
        assert docs.tolist()==manifest['train']and vd.tolist()==manifest['validation']
        tr=m.data(ids);val=m.data(valid)
        masks=token_groups(root,valid,m.device)
        bank=qa_bank(root)
        panels={f'{key}_{j}':m.qa(query_rows(bank,key,rank+4,j))for key in ('common_eval','tail_eval')for j in [0,1]}
        _,base=evaluate(m,None,val,masks,panels)
        orig=float(np.max(np.abs(base-np.load(q/'start.npy'))))
        assert orig<.001
        report['origin_max']=orig
        seed=torch.load(q/'directions.pt',map_location=m.device,weights_only=True)
        for i,(k,r)in enumerate(missing):
            key=label(k,r);dest=q/key
            z=train(m,k,(seed['dirs'],seed['scales']),rank,r,tr,val,masks,panels,dest,False,True)
            assert z['tokens']==131072
            old=folder/key/'eval.npy'
            if old.exists():
                dif=np.abs(np.load(old)-np.load(dest/'eval.npy'))
                report['comparison'][key]={'max':float(dif.max()),'mean':float(dif.mean())}
            check_events(dest,256,131072)
            print(rank,i+1,len(missing),key,z['sparse_err'],report['comparison'].get(key),flush=True)
    write_json(q/'repair.json',report)
    return dict(reused=len(reused),retried=len(missing),tokens_per_retry=131072,qualification=e)
if __name__=='__main__':print(qualify(1,'cpu'))
