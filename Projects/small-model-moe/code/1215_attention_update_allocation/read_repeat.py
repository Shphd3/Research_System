"""Control routing randomness; compare the same gradient with and without the mean input contribution."""
import torch,math,time,os,json,sys
import numpy as np,pandas as pd
import torch.nn.functional as fn
from pathlib import Path
from read_real import ROOT,read
from bridge import save
from split import dense_gates
BASE=ROOT/os.environ.get('RR_LABEL','cpu_replay1')
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
def pieces(pool,b,rank):
    gate=torch.randn(4,pool[0]['input'].shape[-1],generator=torch.Generator().manual_seed(121519+rank))
    gate/=math.sqrt(gate.size(-1))
    summed={'F':[],'T':[]}
    for part in pool:
        probs=dense_gates(fn.linear(part['input'],gate))
        for key in ['F','T']:
            err,a=part[key]
            # [batch, 4, r+1, d]. Last row captures the response of a unit constant.
            fuel=torch.cat((a,a.new_ones((*a.shape[:-1],1))),2)
            stacked=(probs.unsqueeze(-1)*fuel.unsqueeze(-2)).flatten(2,3)
            blocks=torch.bmm(stacked.transpose(1,2),err)
            summed[key].append(blocks.reshape(len(err),4,9,-1))
    return {k:torch.cat(w) for k,w in summed.items()}
def dot(q):
    w,a,h=(z.flatten(1)for z in torch.split(q,[80,80,192],0))
    return torch.cat([t.reshape(80,-1) for t in [(w*w).sum(1),(w*a).sum(1),a@h.T]],1).double().numpy()
def results(y,colors):
    groups=y[:,2:].reshape(80,96,2).mean(-1)
    var=sum(groups[:,colors==k].var(1) for k in set(colors))/16.
    noise=var.mean()**.5
    return dict(self_y=y[:,0].mean(),reverse=y[:,1].mean(),mean=groups.mean(),noise=noise,ratio=y[:,1].mean()/max(noise,1e-15))
@torch.no_grad()
def run():
    assert (BASE/'collected.json').exists()
    meta=read(BASE/'facts.json')
    colors=np.array([x['stratum']for x in meta['high'][::2]])
    t=time.monotonic()
    allrows=[];qa=[];valid=[]
    for b in 'kqvo':
        block=load(ROOT/'rep-r2'/f'basis_{b}.pt')
        directions={k:block[k] for k in ['F','T']}
        src=np.load(ROOT/'rep-r2'/f'profiles_{b}.npz')
        mu={k:torch.tensor(src['signed'][d['indices'].numpy()].copy()) for k,d in directions.items()}
        for k,u in mu.items():assert u.size()==(8,)
        pool=[]
        for subset in ['write','alt','high']:
            for p in sorted(BASE.glob(subset+'_*.pt')):
                batch=load(p)
                x=batch['c'] if b=='o' else batch['x']
                sample={'input':fn.layer_norm(x,(x.size(-1),))}
                for key,d in directions.items():
                    error=batch[b]
                    err=error-(error@d['u'])@d['u'].T
                    sample[key]=(err,x@d['v'])
                pool.append(sample)
        for rank in range(9):
            terms=pieces(pool,b,rank)
            for key in ('F','T'):
                raw=terms[key]
                unshift=raw[:,:,:8,:]
                const=raw[:,:,8:9,:]
                shift=mu[key][None,None,:,None]
                ctrl=torch.randint(0,2,(1,1,8,1),generator=torch.Generator().manual_seed(710412+rank))*2-1
                if ctrl.abs().sum()>0 and (ctrl==1).all():ctrl[:,:,:4,:]=-1
                common=dot(unshift.sum(1))
                expert=dot(unshift)
                origin=dot(unshift-unshift.mean(1,keepdim=True))
                assert np.linalg.norm(expert-origin-common*.25)/np.linalg.norm(expert)<1e-5
                if rank==0:
                    z=np.load(ROOT/'transfer-r3'/f'{b}_{key}.npz')
                    for idx,name in enumerate(('shared','expert')):
                        old=np.column_stack([np.diag(z['write_write'][:,:,idx]),np.diag(z['alt_write'][:,:,idx]),z['alt_high'][:,:,idx]])
                        data=[common,expert][idx]
                        rel=np.linalg.norm(old-data)/np.linalg.norm(old)
                        valid.append(dict(block=b,definition=key,path=name,rel=rel))
                        assert rel<.01,(b,key,name,rel)
                arms={'shared':common,'expert':expert,'plus':common+origin,'pure':origin}
                for label,value in [('center',shift),('sign',shift*ctrl)]:
                    q=unshift-const*value
                    add=dot(q-q.mean(1,keepdim=True))
                    arms[label]=common+add
                    arms['pure_'+label]=add
                for name,y in arms.items():
                    ans=results(y,colors)
                    allrows.append(dict(block=b,definition=key,seed=rank,arm=name,**ans,increase=int((y[:,0]>common[:,0]*(1+1e-4)).sum())))
                for j in range(80):
                    qa.append(dict(block=b,definition=key,seed=rank,fact=meta['write'][j]['fact'],group=meta['write'][j]['group'],
                         **{k:v[j,0] for k,v in arms.items()}))
            print(b,rank,'seconds',round(time.monotonic()-t,2))
    v=pd.DataFrame(allrows)
    save(v,'repeat_gates');save(pd.DataFrame(valid),'repeat_errors');save(pd.DataFrame(qa),'repeat_items')
    report=[]
    for (b,k),dat in v[v.seed!=0].groupby(['block','definition']):
        shared,expert,plus,center,sign=[dat[dat.arm==t].set_index('seed')for t in ['shared','expert','plus','center','sign']]
        rr=expert.noise/shared.noise
        report.append(dict(block=b,definition=k,increase=expert.increase.mean(),min_n=expert.increase.min(),max_n=expert.increase.max(),
              ratio=rr.mean(),minimum=rr.min(),maximum=rr.max(),noise_down=int((center.noise<plus.noise).sum()),
              signal_retained=center.reverse.mean()/plus.reverse.mean(),signal_retained_min=(center.reverse/plus.reverse).min(),
              noise_retained=center.noise.mean()/plus.noise.mean(),snr_change=(center.ratio/plus.ratio).mean(),
              vs_sign=int((center.noise<sign.noise).sum()),mean_term=shared['mean'].mean(),
              center_to_shared=center.ratio.mean()/shared.ratio.mean(),expert_to_shared=expert.ratio.mean()/shared.ratio.mean()))
    stats=pd.DataFrame(report)
    save(stats,'repeat_summary')
    print(stats.round(3).to_string(index=False))
if __name__=='__main__':run()
