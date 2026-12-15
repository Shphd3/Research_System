"""R3 scale checks and R4 sham-write trajectories. Preserve the original R readouts."""
import os,json,time
import torch
from torch.nn import functional as F
import numpy as np
from qwen import Model,load_doc,qa_bank,query_rows,BLOCKS
from tokenizers import Tokenizer
from attention_inputs import MODEL3
from real import load_bases,dump
from split import basis,length,proposal

@torch.no_grad()
def scale_check(root,out,m,ds):
    tok=Tokenizer.from_file(str(MODEL3/'tokenizer.json'))
    z=np.load(ds/f'profiles_{m.name}.npz')
    ids,docs=load_doc(root,'sae_fit',256,strata=True)
    assert np.array_equal(docs,z['fit_docs'])
    U,s,V=basis(m.W)
    data=[]
    for x in ids.reshape(-1,65).reshape(-1,8,65):
        b=m.data(x)
        h=b['h']
        pos,rot=m.rot(h)
        trace={}
        hook=m.block.register_forward_pre_hook(lambda module,args:trace.update(x=args[0]))
        m.run_layers(h,[m.layers[m.i]],pos,rot)
        hook.remove()
        data.append((trace['x']@V).flatten(0,1))
    a=torch.cat(data)
    energy=a.square().mean(0)
    assert np.max(np.abs(z['E']-energy.cpu().numpy())/np.maximum(1e-12,z['E']))<.002
    f=ids[:,:,:64].flatten()
    space={int(i):tok.decode([int(i)]).isspace() for i in np.unique(f)}
    notws=torch.tensor([not space[i]for i in f],device=m.device)
    cent=a-a.mean(0)
    abs0=np.quantile(cent.abs().cpu().numpy(),.90)
    z0=np.quantile((a/energy.sqrt()).abs().cpu().numpy(),.90)
    z1=np.quantile((cent/cent.square().mean(0).sqrt()).abs().cpu().numpy(),.90)
    s0=z['threshold'][1]
    def rate(x,t):return (x.abs()>float(t)).float().mean(0)
    stats=dict(F=rate(a,s0),E=energy,FC=rate(cent,abs0),EC=cent.square().mean(0),
          unit=rate(a/energy.sqrt(),z0),std=rate(cent/cent.square().mean(0).sqrt(),z1),
          F_no_space=rate(a[notws],s0),E_no_space=a[notws].square().mean(0),
          rare_bursts=(a.abs()>3*energy.sqrt()).float().mean(0))
    np.savez(out/f'center_{m.name}.npz',**{k:v.cpu().numpy()for k,v in stats.items()},
             cutoffs=np.array([s0,abs0,z0,z1]),n=int(len(a)),nonws=int(notws.sum()))
    print('centered',m.name,len(a),int(notws.sum()))
def replay(m,panel,route,u,v,series,setting,skip,ref=None):
    p,g=m.initial(True,expert=setting not in ('dense','dense_match'))
    def read():
        with torch.no_grad():
            ce,aux=m.loss(panel,p,g,diag=True)
        return dict(nll=ce.tolist(),gap=aux['gap'].tolist(),margin=aux['margin'].tolist())
    if setting=='dense_match':assert len(ref)==len(series)
    vals=[read()]
    norms=[]
    for j,d in enumerate(series):
        if not j and skip:
            vals.append(vals[0])
            norms.append(0.)
            continue
        losses,aux=m.loss(d,p,g)
        grads=torch.autograd.grad(losses.mean(),[a for a in p if a is not None])
        with torch.no_grad():
            if p[1] is None:step=(grads[0],)
            else:step=proposal(grads[1],u,v,setting)
            rate=.0016 if setting!='dense_match' else ref[j]/length(step).clamp_min(1.e-18)
            for a,x in zip(p,step):a.add_(-rate*x)
            norms.append(float(length(step)*rate))
        vals.append(read())
    return dict(vals=vals,norms=norms,skip=skip,arm=setting)
def run_control(root,out,rank,stage):
    name=BLOCKS[rank]
    m=Model(name)
    old=root/os.environ.get('REP_VERSION','rep-r2')
    u,v=load_bases(old/f'basis_{name}.pt')['F']
    ds=qa_bank(root)
    for r in range(4):
        inp=lambda k,i,o:m.qa(query_rows(ds,k,i,o))
        series=[inp('tail_fit',r,0)]+[inp('common_fit',r*4+i,0)for i in range(4)]
        pan=inp('tail_fit',r,1)
        for skip in (False,True):
            results={}
            for arm in ['a0','a1','equal','dense','dense_match']:
                rec=replay(m,pan,None,u,v,series,arm,skip,results.get('a0',{}).get('norms'))
                if arm=='dense_match':assert np.allclose(rec['norms'],results['a0']['norms'],atol=1e-7)
                if not skip and arm!='dense_match':
                    fn=old/f"qa_{name}_{r}_{'F' if arm!='dense' else 'Dense'}.json"
                    prev=json.loads(fn.read_text())[arm]['finish']['reverse']['nll']
                    err=np.abs(np.array(rec['vals'][-1]['nll'])-prev).max()
                    rec['replay_max_abs']=float(err)
                    assert err<.002,err
                results[arm]=rec
            dump(out/f'sham_{name}_{r}_{int(skip)}.json',results)
        print('sham',name,r)
    scale_check(root,out,m,old)
    return dict(projection=name,sham=4,scale=49152)
