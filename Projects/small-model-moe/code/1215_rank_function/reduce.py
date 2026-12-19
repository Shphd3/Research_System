"""Sequence-paired, feature-equal estimates. Frozen grid. Paired bootstrap of the linearized estimator."""
from loop import *
import csv,collections
from statistics import NormalDist
OUT=Path(__file__).resolve().parents[4]/'daily_research_reports/1215/rank_results'
OUT.mkdir(exist_ok=True,parents=True)
def save(tag,rows):
    with open(OUT/(tag+'.csv'),'w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def stats(dep,alt,e):
    cs=[];vs=[];ifs=[];aa=[];meta=None
    for f in sorted(RUN.glob(f'r{dep}_p{alt}_*.json')):
        if 'smoke' in f.name:continue
        m=json.loads(f.read_text())
        if meta is None:meta=m['meta']
        else:
            for b in meta:
                assert all(meta[b][k]==a for k,a in m['meta'][b].items() if k in meta[b]);meta[b].update(m['meta'][b])
        with np.load(f.with_suffix('.npz'))as a:
            x=a['loss'];acc=a['acc']
            if not cs:
                ref=x[:1];a0=acc[:1];idx=a['idx'];pos=a['pos']
            assert np.array_equal(x[:1],ref) and np.array_equal(a0,acc[:1]) and np.array_equal(idx,a['idx']) and np.array_equal(pos,a['pos'])
        cs+=m['cs']
        d=x[1:]-ref
        v,inf=e.estimate(d);c,ci=e.estimate(d,True)
        z=d.mean(-1,dtype=float)
        vs.append(np.column_stack([z.mean(1),v,v[:,2]-v[:,0],c[:,2]-c[:,0]]))
        ifs.append(np.concatenate([((z-z.mean(1,keepdims=True))/64)[:,:,None],inf,(inf[:,:,2]-inf[:,:,0])[:,:,None],(ci[:,:,2]-ci[:,:,0])[:,:,None]],axis=-1))
        aa.append(np.column_stack([acc[1:].mean((1,2)),(acc[1:]<a0).mean((1,2)),(acc[1:]>a0).mean((1,2))]))
        print(f.stem)
    val=np.vstack(vs);inf=np.vstack(ifs);acc=np.vstack(aa)
    boot=(np.random.default_rng(1596+alt).multinomial(64,[1/64]*64,4000)-1)
    def conf(y,u,cutoff=1.96):
        w=cutoff*np.linalg.norm(u)*np.sqrt(64/63)
        return [float(a) for a in (y,y-w,y+w)]
    def add(row,key,a):
        for suffix,b in zip(['','_lo','_hi'],a):row[key+suffix]=b
    base=dict(model=dep,panel=alt)
    for b in 'QKVO':
        spectra.append(dict(**base,block=b,effective=meta[b]['r_eff'],abs_eff=meta[b]['r_abs'],e99=meta[b]['e99'][0],original=float(ref.mean(dtype=float)),accuracy=float(a0.mean()),**{x['group']:x['panel_features'] for x in e.metadata}))
    gs=['all','high','middle','low','gap','same_token_gap']
    controls=['cut','scale','rand_mean','cut_minus_rand','cut_minus_scale']
    loc={tuple(k):j for j,k in enumerate(cs)}
    for j,(t,b,key,ctrl) in enumerate(cs):
        k,en=meta[b][key]
        row=dict(**base,loop=t,block=b,tag=key,k=k,energy=en,ctrl=ctrl,accuracy=acc[j,0],lost=acc[j,1],gained=acc[j,2])
        for g,name in enumerate(gs):add(row,name,conf(val[j,g],inf[j,:,g]))
        rows.append(row)
    comp={}
    for t,b in sorted({(t,b) for t,b,key,ctrl in cs if ctrl=='cut'}):
        def get(key,ctrl='cut'):
            j=loc[t,b,key,ctrl];return val[j],inf[j]
        for energy in ['e95','e99']:
            if (t,b,energy,'scale')in loc:
                real=get(energy);scale=get(energy,'scale')
                rand=tuple(np.mean(s,axis=0) for s in zip(*(get(energy,'rand'+str(i))for i in range(8))))
                for method,(y,u) in zip(controls,[real,scale,rand,tuple(a-r for a,r in zip(real,rand)),tuple(a-r for a,r in zip(real,scale))]):
                    row=dict(**base,loop=t,block=b,energy=energy,ctrl=method)
                    for g,name in enumerate(gs):add(row,name,conf(y[g],u[:,g]))
                    crows.append(row);comp[t,b,energy,method]=y,u
        ks=sorted([int(key)for i,let,key,ctrl in cs if i==t and let==b and key.isnumeric() and ctrl=='cut'])
        if not ks:continue
        arr=np.stack([get(str(k))[0] for k in ks]);u=np.stack([get(str(k))[1] for k in ks])
        for g,name in enumerate(gs[:4]):
            rep=arr[:,g]+boot@u[:,:,g].T
            kr=np.array(ks+[1024])
            for tol in [.005,.01,.02]:
                def threshold(a):
                    end=np.max(np.where(a>tol,np.arange(len(ks))+1,0),axis=-1)
                    return kr[end]
                x=threshold(arr[:,g]); dist=threshold(rep)
                lo,hi=np.quantile(dist,[.025,.975],method='nearest')
                j=int(np.searchsorted(kr,x))
                thresholds.append(dict(**base,loop=t,block=b,group=name,tol=tol,k=x,prev_k=kr[j-1]if j else 0,boot_lo=lo,boot_hi=hi,prev_loss=arr[j-1,g]if j else '',loss=arr[j,g]if j<len(ks) else 0,nonmonotonic=int((np.diff(arr[:,g])>0).sum())))
                krdata[t,b,g,tol]=(x,dist)
    # Family of 2 rounds x 2 differences x 3 groups and one interaction.
    cutoff=NormalDist().inv_cdf(1-.05/(2*16))
    for t in [1,dep] if dep>1 else [1]:
        if (t,'V',0,.01)not in krdata:continue
        for b in 'QK':
            for energy in ['e95','e99']:
                for kind in controls:
                    if (t,b,energy,kind)not in comp:continue
                    y,u=[j-k for j,k in zip(comp[t,'V',energy,kind],comp[t,b,energy,kind])]
                    row=dict(**base,loop=t,diff='V-'+b,energy=energy,ctrl=kind)
                    for g in [0,3,4,5]:add(row,gs[g],conf(y[g],u[:,g],cutoff))
                    diffs.append(row)
            for tol in [.005,.01,.02]:
                dat={}
                for g in (0,1,3):
                    dat[gs[g]]=tuple(a-bb for a,bb in zip(krdata[t,'V',g,tol],krdata[t,b,g,tol]))
                dat['gap']=tuple(a-bb for a,bb in zip(dat['low'],dat['high']))
                for name,(est,sim) in dat.items():
                    lo,hi=np.quantile(sim,[.025/16,1-.025/16],method='nearest')
                    kdiff.append(dict(**base,loop=t,diff='V-'+b,tol=tol,group=name,kdiff=est,lo=lo,hi=hi))
if __name__=='__main__':
    rows=[];thresholds=[];spectra=[];crows=[];diffs=[];kdiff=[]
    for alt in [0,1]:
        if not (RUN/f'r4_p{alt}_grid.json').exists():continue
        e=Evaluation(OLD,*panel(alt))
        (RUN/f'weights{alt}.json').write_text(json.dumps(e.metadata))
        for dep in ([4]if alt else [4,3,1]):
            if not (RUN/f'r{dep}_p{alt}_grid.json').exists():continue
            krdata={};stats(dep,alt,e)
    for tag,o in [('curves',rows),('boundaries',thresholds),('spectrum',spectra),('e99',crows),('e99_contrasts',diffs),('rank_contrasts',kdiff)]:
        if not o:continue
        if tag.startswith('e99'):
            for en in ['e95','e99']:
                part=[x for x in o if x['energy']==en]
                if part:save(tag.replace('e99',en),part)
        else:save(tag,o)
