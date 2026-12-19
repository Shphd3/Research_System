"""A25. Separate event and residual components inside the same trained fusion."""
import json
import shutil
import numpy as np
import torch
from alias_audit import panel,rate
from measure import datasets
from confirm import restore
from real_results import verify,dump
from util import save,seal,sha,ROOT,HERE

PICKS=(0,1,3,4,5,7,8)


@torch.no_grad()
def collect(m,pack,extended):
    predictions={}
    def put(label,val):predictions.setdefault(label,[]).append(val)
    for n in range(0,len(pack[0]),64):
        rows=pack[0][n:n+64]
        x,y=rows[:,:-1],rows[:,1:]
        t=33
        assert (pack[2][n:n+64,1]==34).all()
        positions=x.new_full((len(x),),t)
        out={}
        def z_hook(layer,inp,o):out['z']=o.float()
        def ev_hook(layer,inp):out['evt']=inp[5]
        hz=m.lm_head.register_forward_hook(z_hook)
        he=m.shared_grouped.register_forward_pre_hook(ev_hook)
        try:
            with torch.autocast('cuda',torch.bfloat16):
                common,full,d=m.traces(x)
                lp=m.target(full,x,y)
        finally:hz.remove();he.remove()
        a=d['combined']['a']
        r=d['r']
        q=r[...,1:]/r[...,1:].sum(-1,keepdim=True).clamp_min(1.e-20)
        gain=r[...,1:].sum(-1,keepdim=True)
        put('a',a[:,t,0])
        put('read',gain[:,t,0])
        put('q',q[:,t])
        put('nll',-lp)
        def forecast(name,parts):
            p=m.distribution(parts,x,positions)[:,0]
            put('pred_'+name,p.argmax(1))
            put('loss_'+name,-m.target(parts,x,y)[:,t])
        forecast('orig',full)
        if not extended:continue
        z=out['z']
        state=d['u']
        event=out['evt'].unsqueeze(-2).expand_as(state[...,1:,:])
        context=m.shared_grouped.beta.float()*d['combined']['grouped']
        shared=d['combined']['u']
        def update(name,s,route=r,flag=None):
            with torch.autocast('cuda',torch.bfloat16):
                scores=m.revise(z,s,route)
            parts=(scores.log_softmax(-1),common[1],common[2])
            if name=='replay':
                torch.testing.assert_close(parts,full,rtol=0,atol=0)
                return
            if flag and n==0:
                with torch.autocast('cuda',torch.bfloat16):reference=m.predict(x,disable=[flag])
                torch.testing.assert_close(parts,reference,rtol=1.e-5,atol=3.e-5)
            forecast(name,parts)
        def assemble(f):
            return torch.cat([((1-f)*shared).unsqueeze(2),
                f.unsqueeze(2)*event+((1-f).unsqueeze(2)*m.shared_grouped.beta.float())*
                    d['combined']['grouped']],dim=2)
        torch.testing.assert_close(assemble(a),state,rtol=1.e-5,atol=2.e-6)
        update('replay',state)
        update('event',assemble(torch.ones_like(a)),flag='eventonly')
        update('context',assemble(torch.zeros_like(a)),flag='contextonly')
        update('fixed',assemble(torch.full_like(a,.5)),flag='fixedmix')
        noU=state.clone()
        noU[...,0,:]=0
        update('removeU',noU)
        update('noslots',torch.cat([state[...,:1,:],a.unsqueeze(-2)*event],2),flag='extras')
        update('event_scaled',torch.cat([torch.zeros_like(state[...,:1,:]),a.unsqueeze(-2)*event],2))
        update('context_scaled',torch.cat([state[...,:1,:],(1-a.unsqueeze(-2))*context],2))
        update('roll',state,torch.cat([r[...,:1],r[...,1:].roll(1,-1)],-1),flag='rollgate')
        update('uniform',state,torch.cat([r[...,:1],r[...,1:].mean(-1,keepdim=True)
                                           .expand_as(q)],-1),flag='flatgate')
    return {k:torch.cat(v).cpu().numpy() for k,v in predictions.items()}


def score(record,plan,idx,world):
    task=plan['mask'];flip=plan['special'];y=plan['answer']
    groups={'ordinary':task==0,'head':task==1,'tail':task==2,'shared':(task==2)&~flip,
             'specific':(task==2)&flip,'head_specific':(task==1)&flip}
    result=[]
    for key,p in record.items():
        if not key.startswith('pred_'):continue
        op=key[5:]
        for name,sel in groups.items():
            v=rate(p,y,sel)
            g=record['a'][sel]
            result.append(dict(world=world,idx=idx,intervention=op,group=name,n=int(sel.sum()//2),
                paired=v,nll=float(record['loss_'+op][sel].mean()),original_a=float(g.mean()),
                a10=float(np.quantile(g,.1)),a90=float(np.quantile(g,.9)),
                original_read=float(record['read'][sel].mean())))
    return result

def main():
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    spec=HERE/'recipes/s62.json'
    names=json.load(open(spec))['queues'][0]
    d=ROOT/'a25'
    d.mkdir(exist_ok=True)
    assert not (d/'manifest.json').exists()
    files=['fusion_inspect.py','combined_memory.py','combined_state.py','operator_memory.py',
           'alias_audit.py','measure.py','confirm.py']
    origin=dict(scripts={a:sha(HERE/a) for a in files},spec=sha(spec),
                checks=sha(ROOT/'checks/a25_inputs.json'))
    if (d/'origin.json').exists():assert json.load(open(d/'origin.json'))==origin
    else:
        for a in files:shutil.copy(HERE/a,d)
        save(d/'origin.json',origin)
    summary=[];checkpoints={}
    for w in [101,102]:
        corpus=ROOT/f'corpus_alias_nested{w}'
        verify(corpus)
        data=datasets(corpus.name,'dev','cuda')
        plan=panel(data,json.load(open(corpus/'truth.json')),'nested')
        same={}
        for j in PICKS:
            arm=names[j]
            src=ROOT/f's62_nested{w}'/f's{w+2000}_{arm}'
            cfg=json.load(open(src/'config.json'))
            info=json.load(open(src/'metrics.json'))
            assert cfg['data']==corpus.name and cfg['dataset_sha256']==sha(corpus/'manifest.json')
            assert cfg['seed']==w+2000 and cfg['arch']['arm']==arm and info['updates']==2048
            assert info['budget']==info['checkpoint']['tokens']==info['tensorboard']['last_token']==4587520
            for label in ['trunk_sha256','stream_sha256']:
                assert same.setdefault(label,info[label])==info[label]
            final=sha(src/'final.pt')
            assert final==info['checkpoint']['sha256']
            key=f'w{w}_id{j}'
            checkpoints[key]=dict(path=str(src),final=final,dev=sha(src/'dev.npz'),config=sha(src/'config.json'),
                                  metrics=sha(src/'metrics.json'),data=cfg['dataset_sha256'],**same)
            f=d/(key+'.npz')
            if not f.exists():
                m=restore(src).eval().requires_grad_(False)
                flows=collect(m,data,j not in [7,8])
                with f.with_suffix('.tmp').open('wb') as fd:
                    np.savez(fd,**flows,final=final)
                f.with_suffix('.tmp').rename(f)
            with np.load(f) as z,np.load(src/'dev.npz') as ref:
                assert str(z['final'])==final
                np.testing.assert_array_equal(z['pred_orig'],ref['pred'])
                np.testing.assert_allclose(z['loss_orig'],ref['ans_loss'],atol=1.e-5,rtol=2.e-5)
                all_nll=z['nll']
                seen=data[0][:,1:].cpu().numpy()!=0
                np.testing.assert_allclose((all_nll*seen).astype('float64').sum(1),ref['loss'],atol=1.e-5,rtol=1.e-5)
                summary+=score(dict(z),plan,j,w)
            print('A25',key,'verified',flush=True)
    dump(d/'summary.csv',summary)
    save(d/'models.json',checkpoints)
    seal(d,dict(origin=origin,models=checkpoints,positions=33))


if __name__=='__main__':main()

