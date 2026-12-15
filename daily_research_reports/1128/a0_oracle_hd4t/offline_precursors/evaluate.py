from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score,normalized_mutual_info_score
from matplotlib import pyplot as plt
from cluster_graph import P,BASE,M
info=pd.read_csv(P/'qwen_feature_stats.csv.gz')
root=info.p_doc.to_numpy()>.2
specific=(~root)&(info.events.to_numpy()>=50)
def masses(lab,j,e):
    k=int(lab.max()+1); f=lab[j]; rows=np.broadcast_to(np.arange(len(j))[:,None],j.shape);ok=f>=0
    return np.bincount((rows[ok]*k+f[ok]),weights=e[ok],minlength=len(j)*k).reshape(len(j),k)
def concentration(u,den):
    u=np.sort(u,axis=1);return np.column_stack([u[:,-1],u[:,-2:].sum(1),u.sum(1)])/den.clip(1e-20)[:,None]
def docmeans(vals):
    return np.nanmean(vals.reshape(-1,64,vals.shape[-1]),axis=1)
def shuffle(lab,bins,rng):
    new=lab.copy()
    for b in np.unique(bins):
        s=np.flatnonzero((lab>=0)&(bins==b));new[s]=rng.permutation(lab[s])
    return new
def ci(doc):
    rng=np.random.default_rng(710);n=len(doc)
    return np.quantile(np.mean(doc[rng.integers(0,n,(500,n))],axis=1),[.025,.975],axis=0)
def fields(j,e):
    return (e*specific[j]).sum(1),(e*root[j]).sum(1)
def main():
    test=np.load(P/'qwen_test.npz');build=np.load(P/'qwen_build.npz')
    assert not set(test['doc'])&set(build['doc'])
    j=test['j'].reshape(-1,50);e=test['v'].reshape(-1,50)**2
    den,re=fields(j,e); valid=den>0
    w=np.bincount(build['j'].ravel(),weights=build['v'].ravel()**2,minlength=len(root))
    # Joint bins hold both frequency and coefficient energy approximately fixed.
    def bins(x,n):return np.searchsorted(np.quantile(x[specific],np.arange(1,n)/n),x,side='right')
    strata=bins(info.events.to_numpy(),10)*5+bins(w,5)
    labs=np.load(P/'qwen_labels.npz');rows=[];maskrows=[];byfreq=[]
    for name in labs.files:
        if name.startswith(('local','parent')):continue
        lab=labs[name]
        if lab.max()<0:
            rows.append(dict(method=name,metric='empty',observed=0));continue
        u=masses(lab,j,e);v=concentration(u,den);v[~valid]=np.nan;mean=docmeans(v)
        rng=np.random.default_rng(112621);rep=[]
        for _ in range(12):
            u0=masses(shuffle(lab,strata,rng),j,e);r=concentration(u0,den);r[~valid]=np.nan;rep.append(docmeans(r))
        null=np.mean(rep,axis=0);gap=mean-null;lo,hi=ci(gap)
        win=u.argmax(1);live=u.sum(1)>0; load=np.bincount(win[live],minlength=u.shape[1])/live.sum()
        for col,metric in enumerate(['top1','top2','assigned']):
            rows.append(dict(method=name,metric=metric,observed=np.mean(mean[:,col]),shuffle=np.mean(null[:,col]),difference=np.mean(gap[:,col]),ci_low=lo[col],ci_high=hi[col],min_load=load.min(),max_load=load.max(),no_specific=(~valid).mean()))
        if name!='token_7':continue
        for role,m in [('root',root),('specific',specific),('low_support',info.events.to_numpy()<50)]:
            byfreq.append(dict(role=role,feature_count=m.sum(),prefix_test_event_share=m[j].mean(),prefix_test_energy_share=(e*m[j]).sum()/e.sum()))
        rho=den/(den+re).clip(1e-20);total=u.sum(1);norm=np.divide(u,total[:,None],out=np.zeros_like(u),where=total[:,None]>0);qsorted=np.sort(norm,axis=1)
        for cut in [.1,.2,.3]:
            m=(rho>cut)&live
            loads=np.bincount(win[m],minlength=u.shape[1])/m.sum()
            maskrows.append(dict(rho_threshold=cut,valid_fraction=m.mean(),top1_q=qsorted[m,-1].mean(),top2_q=qsorted[m,-2:].sum(1).mean(),two_groups_ge_10pct=((u[m]>=.1*den[m,None]).sum(1)>=2).mean(),load=loads.tolist(),gini=np.abs(loads[:,None]-loads).sum()/(2*len(loads))))
        np.savez_compressed(P/'qwen_teacher_example.npz',doc=test['doc'],q=norm.astype('float32').reshape(-1,64,u.shape[-1]),specific_energy=den.astype('float32').reshape(-1,64),rho=rho.astype('float32').reshape(-1,64),assigned=total.astype('float32').reshape(-1,64))
    pd.DataFrame(rows).to_csv(P/'routing_coverage.csv',index=False);pd.DataFrame(byfreq).to_csv(P/'heldout_energy.csv',index=False)
    (P/'teacher_masks.json').write_text(json.dumps(maskrows,indent=2))
    print(pd.DataFrame(rows).query("method=='token_7'").to_string(index=False))
    # Independent domain labels from external four-topic panels, not DCLM sources.
    L=BASE.parent/'1123_four_leaf/scaling_1124/last_layer'
    rows=[];fig,axs=plt.subplots(2,2,figsize=(8,5),layout='constrained')
    for i,panel in enumerate(['se','arxiv']):
        docs=json.load(open(L.parent/'docs.json' if panel=='se' else L/'arxiv.json'))
        t=np.load(L/f'{panel}{M}.npz');ds=np.array([d['split']=='test' for d in docs]);lens=t['length'][ds]
        keep=np.arange(64)[None,:]<lens[:,None];jj=t['j'][ds][keep];ee=(t['v'][ds][keep])**2
        domain=np.repeat(np.array([d['leaf'] for d in docs])[ds],lens)
        classes,idom=np.unique(domain,return_inverse=True)
        for o,key in enumerate(['parent_4','tree_4_8']):
            
            if labs[key].max()<0:
                axs[i,o].set_title(f'{panel} | empty partition');continue
            g=masses(labs[key],jj,ee);agg=np.stack([g[idom==l].sum(0) for l in range(len(classes))])
            heat=agg/agg.sum(1,keepdims=True).clip(1e-20); ax=axs[i,o];im=ax.imshow(heat,vmin=0,vmax=1,cmap='Blues',aspect='auto');ax.set_yticks(range(len(classes)),classes);ax.set(xlabel='Feature group',title=f'{panel.upper()} | {key}')
            has=g.sum(1)>0; sel=g[has].argmax(1);dom=idom[has];counts=np.zeros_like(agg);np.add.at(counts,(dom,sel),1)
            rows.append(dict(panel=panel,method=key,heldout_docs=int(ds.sum()),tokens=len(domain),votes=int(has.sum()),purity=counts.max(0).sum()/has.sum(),mi_bits=mutual_info_score(dom,sel)/np.log(2),nmi=normalized_mutual_info_score(dom,sel),leaf_names=classes.tolist(),energy_rows=heat.tolist()))
    fig.colorbar(im,ax=axs,label='Share of assigned coefficient energy',shrink=.75);fig.savefig(P/'domain_alignment.png',dpi=450)
    (P/'external_domain_alignment.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
