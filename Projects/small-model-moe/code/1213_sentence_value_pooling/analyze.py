"""Paired story estimates for E03. Reads immutable forward shards, no model load."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np

L=[3,13,23]
READ=['P','S','X4','X5','midS','midX4','midX5']+[f'R{i}' for i in range(9)]
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def read(root):
    d=root/'full'
    rec=json.loads((d/'receipt.json').read_text())
    assert rec['complete'] and rec['layers']==L and rec['read']==READ
    assert rec['sources']==['base','related','unrelated']
    store={k:[] for k in ('scores','native','keys','ids','cids','answer','cosines')}
    audits=[]
    for batch in rec['shards']:
        p=d/batch['name']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==batch['sha256']
        with np.load(p) as shard:
            z=dict(shard)
            for k in store: store[k].append(z[k][:,:36] if k=='ids' else z[k])
            n=len(z['keys'])
            bits=z['change_bits']>0
            expected=np.ones_like(bits)
            expected[:,:,0]=z['source_mask'][:,None]
            expected[:,:,4:7,:,:9]=False
            expected[:,:,4:7,:,27:]=False
            assert not (bits & ~expected).any()
            assert np.all((z['position_norm']>0)==bits)
            assert np.all(z['value_norm'][:,:,0,0]==0)
            assert np.all(np.sort(z['rand'],axis=1)==np.arange(36).reshape(4,9).T)
            for li,l in enumerate(L):
                for ri,r in enumerate(READ):
                    for si,source in enumerate(rec['sources']):
                        idx=(slice(None),li,ri,si)
                        actual=bits[idx].sum(-1)
                        audits.append(dict(shard=p.name,layer=l,read=r,source=source,n=n,
                            mask=expected[idx].sum(-1)[0],changed_min=actual.min(),changed_max=actual.max(),
                            changed_mean=actual.mean(),change_outside=0,
                            attention_max_error=batch['check'][f'L{l}_attention'],
                            target_mass=z['weight_on_target'][idx].mean(),actual_mass=z['weight_on_change'][idx].mean(),
                            dz_mean=z['output_norm'][idx].mean(),dz_min=z['output_norm'][idx].min()))
    data={k:np.concatenate(v) for k,v in store.items()}
    f,u,q,t=data['keys'].T
    index=np.lexsort((t,q,f,u))
    assert np.array_equal((u*2048+f*16+q*4+t)[index],np.arange(4096))
    data={k:v[index] for k,v in data.items()}
    return data,audits

def similarity(ids,cos,f):
    # One prefix per story and color arrangement. Within heads first.
    b=len(ids)
    out=np.zeros((b,3,2))
    weights=np.zeros(b)
    coverage=[]
    for gap in range(1,8):
        i=np.arange(36-gap); j=i+gap
        valid=(i%9!=8)&(j%9!=8)&(ids[:,i]!=ids[:,j])
        masks=[valid&(i//9==j//9),valid&(i//9!=j//9)]
        count=[k.sum(1) for k in masks]
        good=(count[0]>0)&(count[1]>0)
        weights+=good
        for k in range(2):
            out[good,:,k]+=((cos[:,:,i,j]*masks[k][:,None]).sum(-1)[good]/count[k][good,None])
        coverage.append(dict(distance=gap,eligible_prefixes=int(good.sum()),within=int(count[0][good].sum()),
                             across=int(count[1][good].sum())))
    assert (weights>0).all()
    av=(out/weights[:,None,None]).reshape(128,4,3,2).mean(1)
    return av,coverage

def panel(data,style,root,sim):
    a={k:v[style*2048:(style+1)*2048] for k,v in data.items()}
    f,u,q,t=a['keys'].T
    n=len(f); ind=np.arange(n)
    rel=ind^(1<<(q%2)); other=ind^4
    assert np.all(q[other]==(q^1)) and np.all(a['ids'][other]==a['ids'])
    c=a['answer']; alt=a['answer'][rel]; cid=a['cids'][ind,c]
    assert np.all(alt==(c^2))
    z=a['scores'].astype(float)
    # Use the native whole-model answer as P0 after the no-op comparison passed.
    assert (z[:,:,0,0,5]==a['native'][:,None,5]).all()
    z[:,:,0,0,:]=a['native'][:,None,:]
    def marg(z0):
        return z0[ind,:,:,:,c]-z0[ind,:,:,:,alt]
    m=marg(z)
    switched=marg(z[other])
    dr=m[:,:,:,0]-m[:,:,:,1]
    du=m[:,:,:,0]-m[:,:,:,2]
    effect=dr-du
    h=dr-(switched[:,:,:,0]-switched[:,:,:,2])
    ce=z[:,:,:,0,4]
    delta=ce-ce[:,:,0:1]
    dm=m[:,:,:,0]
    ok=(z[:,:,:,0,5]==cid[:,None,None])&(z[:,:,:,0,6]>0)
    paired=ok&ok[rel]
    binary=(dm>0)&(dm[rel]>0)
    eligible=paired[:,0,0]
    assert (paired[:,:,0]==eligible[:,None]).all()
    lost=(~paired)&eligible[:,None,None]
    pos=ind<rel
    assert pos.sum()==1024
    den=eligible[pos].reshape(128,8).sum(1)
    group={'P':[0],'S':[1],'X4':[2],'X5':[3],'X':[2,3],'midS':[4],'midX':[5,6],'R':list(range(7,16))}
    obs={'dr':dr,'du':du,'abs_dr':abs(dr),'abs_du':abs(du),'F':effect,'H':h,'CE':ce,'dCE':delta,
         'margin':dm,'drop':dm[:,:,0:1]-dm,'paired':paired,'binary':binary,'correct':ok}
    out={}
    for k,v in obs.items():
        x=v.reshape(128,16,3,16).mean(1)
        for label,ix in group.items():out[label,k]=x[:,:,ix].mean(2)
    for k,v in [('within',sim[...,0]),('across',sim[...,1]),('similarity',sim[...,0]-sim[...,1])]:
        out['P',k]=v
    out['R','within_draw_sd_dCE']=delta[:,:,7:].std(2).reshape(128,16,3).mean(1)
    for label,ix in group.items():
        num=lost[pos].reshape(128,8,3,16).sum(1)[:,:,ix].mean(2)
        out[label,'loss']=num
    for label in ('S','X','P'):
        for j in range(4):
            out[label,'F_q'+str(j)]=effect[q==j][:,:,group[label]].mean(2).reshape(128,4,3).mean(1)
        for j in (0,1):
            out[label,'F_dir'+str(j)]=effect[pos==(j==0)][:,:,group[label]].mean(2).reshape(128,8,3).mean(1)
    out['test','R']=out['S','F']-.9*out['P','F']
    out['test','G']=out['S','F']-out['X','F']-.1*out['P','F']
    for label in ['X','X4','X5']:
        out['test','S-'+label]=out['S','F']-out[label,'F']
    out['test','inner']=out['midS','F']-out['midX','F']
    for k in ['dCE','drop','loss']:
        out['test','S-X_'+k]=out['S',k]-out['X',k]
    # Paired, directional records are retained separately from the family estimates.
    np.savez_compressed(root/f'directed_{style}.npz',**obs,keys=a['keys'],eligible=eligible,lost=lost,answer=c,competitor=alt)
    return out,den

def intervals(out,den,weights,style):
    matrix=[];labels=[];targets=[];fraction=[]
    pre={'P':['margin','binary','dr','F','H','abs_dr','abs_du'],
         'S':['dr','H','abs_dr','abs_du','dCE','drop','loss']}
    for (branch,k),v in out.items():
        for i,l in enumerate(L):
            labels.append((l,branch,k))
            targets.append(branch=='test' or k in pre.get(branch,[]))
            fraction.append(k.endswith('loss'))
            matrix.append(v[:,i])
        if branch=='S' and k in ['dCE','drop','loss']:
            labels.append(('13-3','test',k))
            targets.append(True);fraction.append(k=='loss')
            matrix.append(v[:,1]-v[:,0])
    arr=np.stack(matrix,1).astype(float)
    assert np.isfinite(arr).all() and len(arr)==128
    avg=arr.mean(0);boot=weights@arr/128
    frac=np.array(fraction)
    assert den.sum()>0 and (weights@den>0).all()
    avg[frac]=arr[:,frac].sum(0)/den.sum()
    boot[:,frac]=boot[:,frac]*128/(weights@den)[:,None]
    qlo,qhi=np.percentile(boot,[2.5,97.5],axis=0)
    sd=boot.std(axis=0,ddof=1)
    keep=np.array(targets)&(sd>1e-12)&(style==0)
    critical=0
    if keep.any():
        maximum=np.max(np.abs((boot[:,keep]-avg[keep])/sd[keep]),axis=1)
        critical=np.percentile(maximum,95)
    rows=[]
    for j,(l,b,k) in enumerate(labels):
        rows.append(dict(style=['name','use'][style],layer=l,read=b,metric=k,mean=avg[j],lo=qlo[j],hi=qhi[j],
                    sim_lo=avg[j]-critical*sd[j] if keep[j] else '',sim_hi=avg[j]+critical*sd[j] if keep[j] else '',
                    numerator=arr[:,j].sum() if frac[j] else '',denominator=int(den.sum()) if frac[j] else '',
                    families=128))
    return rows,dict(critical=critical,simultaneous=int(keep.sum()),eligible=int(den.sum()),pairs=1024)

def main(root,results):
    results.mkdir(parents=True,exist_ok=False)
    data,audits=read(root)
    write(results/'audit.csv',audits)
    idx=np.flatnonzero((data['keys'][:,1]==0)&(data['keys'][:,2]==0))
    sim,coverage=similarity(data['ids'][idx],data['cosines'][idx],data['keys'][idx,0])
    write(results/'distances.csv',coverage)
    ids=np.random.Generator(np.random.PCG64(1213202631)).integers(0,128,size=(20000,128))
    np.save(results/'resample.npy',ids.astype(np.uint8))
    weights=np.array([np.bincount(r,minlength=128) for r in ids],dtype=float)
    rows=[];meta={}
    for style in [0,1]:
        obs,den=panel(data,style,results,sim)
        np.savez(results/f'stories_{style}.npz',**{f'{x}__{y}':v for (x,y),v in obs.items()},denominator=den)
        records,meta[style]=intervals(obs,den,weights,style)
        rows+=records
    write(results/'results.csv',rows)
    (results/'analysis.json').write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
