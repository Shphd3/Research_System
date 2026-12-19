"""Recount a change in learned function at fixed held-out prefixes.

No definition of solver uses the truth tables. These tables are only for
validation and scoring once both corresponding models have been frozen.
"""
from util import ROOT,HERE,sha,save,seal,json,np,shutil
from real_results import verify,dump
from badge_deltas import sample_weights,delta_ci
from alias_results import pairs
from alias_audit import panel,restore,datasets
from switch_data import validate
import torch


def joined(old,new,initial,final,mask):
    first=pairs(old,initial,mask)
    last=pairs(new,final,mask)
    return float((first&last).mean())


def changed(old,new,mask):
    assert mask.any() and np.array_equal(mask[::2],mask[1::2])
    return float((old[mask]!=new[mask]).reshape(-1,2).all(1).mean())


def assignments(q,plan):
    dist=np.square(q[:,None].astype('float64')-q[plan['heads']]).sum(-1)
    return (dist.argmin(1)==plan['group'])&((dist==dist.min(1,keepdims=True)).sum(1)==1)


@torch.no_grad()
def transplant(original,data,old,new):
    """Only change the 4 relative gate weights. Retain all parameters of the original model."""
    m=restore(original).requires_grad_(False)
    out=[]
    for j,block in enumerate(data[0].split(64)):
        x=block[:,:-1]
        a=j*64
        b=a+len(block)
        m.fair_watch=False
        idx=torch.full((len(x),),33,dtype=torch.long,device=x.device)
        def read(pred):
            return m.distribution(pred,x,idx)[:,0].argmax(-1).cpu().numpy()
        store=[]
        hook=m.lm_head.register_forward_hook(lambda layer,inputs,v:store.append(v.float()))
        try:
            with torch.autocast('cuda',torch.bfloat16):
                common,pred,info=m.traces(x)
        finally:hook.remove()
        assert len(store)==1 and np.array_equal(read(pred),old['raw'][a:b])
        route=info['r'].clone()
        c=route[:,33,1:].sum(-1,keepdim=True)
        q=route[:,33,1:]/c.clamp_min(1.e-30)
        assert np.array_equal(q.cpu().numpy(),old['q'][a:b])
        route[:,33,1:]=c*torch.tensor(new['q'][a:b],device=x.device)
        with torch.autocast('cuda',torch.bfloat16):
            lp=m.revise(store[0],info['u'],route).log_softmax(-1)
        out.append(read((lp,*common[1:])))
    return np.concatenate(out)


def score(y0,y1,z0,z1,p0,p1,cross):
    a=z0['pred'];b=z1['pred']
    diff=y0!=y1
    task=p0['mask']
    rare=task==2
    flag=rare&p0['special']
    stable=flag&~diff
    assert np.array_equal(task,p1['mask']) and np.array_equal(p0['special'],p1['special'])
    assert np.array_equal(y0,p0['answer']) and np.array_equal(y1,p1['answer'])
    assert diff.sum()==512 and stable.sum()==1024 and not (diff&~flag).any()
    assert np.array_equal(y0[p0['sibling']][diff],y1[diff])
    assert np.array_equal(y1[p1['sibling']][diff],y0[diff])
    assert np.array_equal(z0['answer'],y0) and np.array_equal(z1['answer'],y1)
    masks={'changed':diff,'stable':stable,'shared':rare&~flag,'head':task==1,'regular':task==0}
    stats={}
    for label,m in masks.items():
        stats[label+'_n']=int(m.sum()//2)
        stats[label+'_both']=joined(a,b,y0,y1,m)
        stats[label+'_first']=float(pairs(a,y0,m).mean())
        stats[label+'_second']=float(pairs(b,y1,m).mean())
        stats[label+'_switch']=changed(a,b,m)
    stats['selective']=stats['changed_switch']-stats['stable_switch']
    for label,v,y in [('new_keeps_old',b,y0),('old_already_new',a,y1)]:
        stats[label]=float(pairs(v,y,diff).mean())
    stats['works']=int(all(stats[k+'_both']>=t for k,t in
                 [('changed',.80),('stable',.80),('shared',.90),('head',.95),('regular',.99)]))
    if cross is not None:
        assert np.array_equal(z0['raw'],a) and np.array_equal(z1['raw'],b)
        stats['transplant']=joined(a,cross,y0,y1,diff)
        stats['donor_right']=float(pairs(cross,y1,diff).mean())
        stats['control_right']=float(pairs(cross,y0,stable).mean())
        stats['local']=joined(z0['sibling'],z1['sibling'],y1,y0,diff)
        good=assignments(z0['q'],p0)&assignments(z1['q'],p1)
        stats['reassigned']=float(good[diff].reshape(-1,2).all(1).mean())
        stats['gate_pass']=int(stats['works'] and stats['transplant']>=.8 and stats['reassigned']>=.8)
    return stats


def run():
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    spec=HERE/'recipes/s51.json'
    cfg=json.load(open(spec))
    reference=json.load(open(HERE/'recipes/s48.json'))
    subset=sum(cfg['queues'],[])
    assert subset==[sum(reference['queues'],[])[v] for v in cfg['paired_ids']]
    rows=[];evidence={}
    d=ROOT/'s51_switch'
    if not d.exists():
        d.mkdir();shutil.copy(spec,d);shutil.copy(__file__,d)
    assert sha(__file__)==sha(d/'switch_results.py') and sha(spec)==sha(d/spec.name)
    if (d/'manifest.json').exists():verify(d);return
    for w in cfg['worlds']:
        orig=ROOT/f'corpus_alias_nested{w}'
        alt=ROOT/f'corpus_alias_switch{w}'
        validate(orig,alt)
        data=[orig,alt]
        train=[ROOT/f'{t}_nested{w}' for t in ('s48','s51')]
        audit=[ROOT/(a.name+'_eval_alias') for a in train]
        for directory in data+train+audit:
            verify(directory)
            evidence[directory.name]=sha(directory/'manifest.json')
        pack=[datasets(c.name,'eval','cuda') for c in data]
        p=[panel(b,json.load(open(c/'truth.json')),'nested') for b,c in zip(pack,data)]
        for i,arm in enumerate(subset):
            k=f's{2000+w}_{arm}'
            v=[json.load(open(h/k/'metrics.json')) for h in train]
            for field in ['trunk_sha256','router_start_sha256','expert_sha256','head_sha256','params','budget','updates','seed']:
                assert v[0].get(field)==v[1].get(field)
            assert v[0]['stream_sha256']!=v[1]['stream_sha256']
            config=[json.load(open(h/k/'config.json')) for h in train]
            assert config[0]['data_seed']==config[1]['data_seed']
            assert v[0]['budget']==4587520
            z=[dict(np.load(h/(k+'_pred.npz'))) for h in audit]
            cross=None
            if (audit[0]/(k+'_q.npz')).exists():
                for f,h in zip(z,audit):
                    f.update(dict(np.load(h/(k+'_q.npz'))))
                output=d/f'w{w}_{i}.npy'
                if not output.is_file():np.save(output,transplant(train[0]/k,pack[0],*z))
                cross=np.load(output)
            s=score(p[0]['answer'],p[1]['answer'],*z,*p,cross)
            rows.append(dict(id=i,arm=arm,world=w,**s))
            print(w,i,s['changed_both'],s['stable_both'],s.get('transplant'),flush=True)
    scheme=sample_weights(len(cfg['worlds']))
    result=[];gaps=[]
    for i,arm in enumerate(subset):
        stats=[r for r in rows if r['id']==i]
        values={k:np.array([r[k] for r in stats]) for k in stats[0] if k not in ('arm','id','world')}
        s={k:float(v.mean()) for k,v in values.items()}
        for k in ('works','gate_pass'):
            if k in s:s[k]=int(values[k].sum())
        u=values['selective']
        s['sel_lo'],s['sel_hi']=map(float,delta_ci(u,scheme))
        s['positive']=int((u>0).sum())
        s['success']=int(s['works']>=7 and s['sel_lo']>0 and s['positive']>=6)
        result.append(dict(id=i,arm=arm,**s))
        if i:
            for key in ['changed_both','stable_both','shared_both','selective']:
                z=np.array([r[key]for r in rows if r['id']==0])-values[key]
                lo,hi=delta_ci(z,scheme)
                gaps.append(dict(left=0,right=i,group=key,delta=z.mean(),lo=lo,hi=hi,positive=(z>0).sum()))
    dump(d/'worlds.csv',rows);dump(d/'stats.csv',result);dump(d/'paired.csv',gaps)
    save(d/'evidence.json',evidence);seal(d,dict(tag='s51',paired='s48',worlds=cfg['worlds']))


if __name__=='__main__':run()

