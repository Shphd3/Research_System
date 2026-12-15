"""Score native adaptations without reusing training or dev pages for reported behavior."""
from natural_stream import WORK,fcsv,sha,dump
from pathlib import Path
import numpy as np,sys,itertools,json
from collections import defaultdict
def js(f):return json.load(open(f))
def first(status,w):
    indices=np.where(np.convolve(status.astype(int),np.ones(w),'valid')==w)[0]
    return (int(indices[0])*20,int(indices[0]+w-1)*20) if len(indices) else (-1,-1)
def keyrows(index):
    q=[index['samples'][j] for j in index['arrays']['test']]
    for j in range(0,len(q),4):
        assert len({x['group'] for x in q[j:j+4]})==1
        assert len({x['fact'] for x in q[j:j+2]})==1
        assert len({x['fact'] for x in q[j+2:j+4]})==1
        assert q[j]['fact']!=q[j+2]['fact']
    names=[q[i]['rel'] for i in range(0,160,40)]
    assert len(set(names))==4
    return names
def judge(nll,kind):
    sign=nll[...,1]-nll[...,0]
    sign=sign*np.array([1.,-1.,1.])
    main=(sign>0).reshape(*sign.shape[:-2],4,10,2,2,3)
    return main.all((-1,-2)),main[...,0].all(-1),main[...,:2].all((-1,-2))
def load(d):
    settings=js(d/'chosen.json');idx=js(d/'index.json')
    lengths=np.array(idx['full_lengths']['test']).reshape(160,3,2)
    names=keyrows(idx)
    orders=[j[0] for j in settings['settings']]
    labels=[int(z.parent.name.split('_')[1]) for z in sorted(d.glob('trial_*/conditions.json')) if (d/('rand_'+z.parent.name.split('_')[1])/'conditions.json').exists()]
    data=defaultdict(list)
    for key in labels:
        gr=[]
        for purpose in ('trial','rand'):
            parent=d/f'{purpose}_{key}';info=js(parent/'conditions.json')
            assert info['sha']==sha(parent/'scores.npz')
            gr.append(dict(np.load(parent/'scores.npz')))
        assert (gr[0]['indices']==gr[1]['indices']).all()
        assert (gr[0]['steps']==np.arange(0,161,20)).all()
        for name in ('tail','full','public','train'):
            data[name].append(np.concatenate([z[name] for z in gr]))
        data['hash_load'].append(gr[1]['load'].mean()/16)
    y={k:np.stack(v) for k,v in data.items()}
    assert max(np.abs(y[k][:,:,0]-y[k][0,0,0]).max() for k in ('tail','full','public'))<.0006
    y['strict'],y['base'],y['switch']=judge(y['full'][...,0],'joint')
    y['avg']=judge(y['full'][...,0]/lengths,'avg')[0]
    y['first']=judge(y['full'][...,1],'first')[0]
    y['nll']=y['tail'].reshape(*y['tail'].shape[:3],4,10,4)
    y['ans']=y['full'][...,0,0,0].reshape(y['nll'].shape)
    assert (y['strict'][:,:,0].sum((-3,-2,-1))==46).all()
    return settings,y,orders,labels,names
def summarise(d,out):
    settings,y,orders,labels,names=load(d)
    scales=[('primary',settings.get('primary',settings['dev_gain']))]
    if 'primary' in settings:scales.append(('recalibrated',settings['dev_gain']))
    assert all(gg>0 for _,gg in scales)
    times=np.arange(0,161,20);public=y['public']
    rel=public-public[:,:,0:1]
    worstmean=np.maximum.accumulate(rel.mean(-1),2)
    worse=np.maximum.accumulate((rel>.1).mean(-1),2)
    public_ok=(worstmean<=.01)&(worse<=.05)
    metrics=('nll','ans','first','base','switch','strict','avg')
    details=[];gates=[];grouped=defaultdict(list)
    for s,key in enumerate(labels):
        for j,tag in enumerate(orders):
            loss=y['nll'][s,j].mean((1,2,3))
            strict=y['strict'][s,j].mean((2,3))
            head=dict(tag=tag,seed=key,qk=settings['settings'][j][1],v=settings['settings'][j][2])
            for t,p in enumerate(times):
                z=dict(**head,step=p,tokens=16*p,tail_targets=4*p,public=public[s,j,t].mean(),guard=public_ok[s,j,t],
                    change=rel[s,j,t].mean(),worst_mean=worstmean[s,j,t],worst_frac=worse[s,j,t],
                    train=y['train'][s,j,max(0,p-20):p].mean() if p else '',load=.25 if tag!='hash' else y['hash_load'][s])
                for k,name in enumerate(names+['all']):
                    r=dict(**z,rel=name)
                    for m in metrics:
                        v=y[m][s,j,t]
                        r[m]=np.mean(v if name=='all' else v[k])
                    details.append(r)
            for (mode,ref),frac,pct,w in itertools.product(scales,[0.,.5,.75,1.],[0.,.7,.8,.9],[1,3]):
                if frac==0. and pct==0.:continue
                below=loss<=loss[0]-frac*ref if frac else np.ones(len(times),bool)
                ok=(strict.mean(-1)>=pct-1e-8)&(strict.min(-1)>=pct-.1-1e-8)
                status=public_ok[s,j]&below&ok
                i,c=first(status,w)
                r=dict(**head,scale=mode,gain=ref,relative=frac,loss_max=loss[0]-frac*ref if frac else '',required=pct,w=w,
                    first=i,confirm=c,pass_all=i>=0,public_all=public_ok[s,j,-1],exit_loss=loss[-1],exit_strict=strict[-1].mean())
                gates.append(r);grouped[mode,frac,pct,w,tag].append(r)
    fcsv(out/'paths.csv',details);fcsv(out/'gates.csv',gates)
    summary=[];seeds=len(labels)
    for (mode,ratio,pct,w,tag),v in grouped.items():
        x=np.array([p['first'] for p in v]);valid=x>=0
        r=dict(tag=tag,scale=mode,fraction=ratio,strict=pct,w=w,cutoff=v[0]['loss_max'],n=seeds,passed=valid.sum(),guarded=sum(z['public_all'] for z in v),
             start=np.median(x) if valid.all() else '',confirm=np.median(x)+(w-1)*20 if valid.all() else '')
        for base in ['tuned','weighted']:
            b=np.array([p['first'] for p in grouped[mode,ratio,pct,w,base]])
            c=(w-1)*20
            for delta,label in [(0,'start'),(c,'confirm')]:
                r['ratio_'+base+'_'+label]=np.median((b+delta)/(x+delta)) if min(x)>0 and min(b)>0 else ''
        summary.append(r)
    fcsv(out/'summary.csv',summary)
    outrows=[];comp=[];docs=[]
    gen=np.random.default_rng(412)
    boot=np.stack([gen.multinomial(10,[.1]*10,2000)/10 for _ in range(4)],1)
    bw=gen.multinomial(seeds,np.full(seeds,1/seeds),2000)/seeds
    for t,step in enumerate(times):
        for j,tag in enumerate(orders):
            for k,name in enumerate(names+['all']):
                sl=slice(k,k+1) if name!='all' else slice(None)
                r=dict(tag=tag,step=step,rel=name,passed_public=int(public_ok[:,j,t].sum()),n=seeds,public_worst=worstmean[:,j,t].max(),
                     frac_worst=worse[:,j,t].max(),public_d=rel[:,j,t].mean())
                for m in metrics:
                    vals=y[m][:,j,t,sl]
                    r[m]=vals.mean();r[m+'_min']=vals.mean((1,2,3)).min();r[m+'_max']=vals.mean((1,2,3)).max()
                outrows.append(r)
            for m in ['nll','strict','avg','ans']:
                raw=y[m][:,j,t].mean(-1)
                if t in (0,4,8):
                    for ri,nm in enumerate(names):
                        for u in range(10):
                            docs.append(dict(tag=tag,step=step,metric=m,rel=nm,pair=u,value=raw[:,ri,u].mean()))
                for base in ('tuned','weighted'):
                    v=raw-y[m][:,orders.index(base),t].mean(-1)
                    zz=np.einsum('srk,brk->bsr',v,boot)
                    dist=(zz.mean(-1)*bw).sum(1)
                    comp.append(dict(tag=tag,step=step,ref=base,metric=m,diff=v.mean(),lo=np.quantile(dist,.025),hi=np.quantile(dist,.975)))
    fcsv(out/'curve.csv',outrows);fcsv(out/'diff.csv',comp);fcsv(out/'pairs.csv',docs)
    print('streams',labels)
    for r in outrows:
        if r['step']==160 and r['rel']=='all':print(r['tag'],r['passed_public'],round(r['nll'],4),round(r['strict'],4),round(r['public_d'],4))
    dump(out/'verified.json',dict(n=seeds,initial_pass=46,initial_queries=80,steps=160,effective_targets=2560,hash_mean=float(y['hash_load'].mean()),hash_range=[float(y['hash_load'].min()),float(y['hash_load'].max())]))
if __name__=='__main__':
    d=WORK/sys.argv[2];d.mkdir();summarise(WORK/sys.argv[1],d)
