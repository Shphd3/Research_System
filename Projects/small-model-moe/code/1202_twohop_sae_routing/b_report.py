"""Pair seeds and resample matched table combinations / source stories, 1000 draws."""
from pathlib import Path
import json,re,warnings
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from b_panels import B,read,SEEDS
out=B.parent
def paired(df,unit,field):
    """Multilevel paired bootstrap: resample paired seeds and source units together."""
    a=df.copy()
    if 'seed' not in a:a['seed']=0
    table=a.groupby(['seed',unit])[field].mean().unstack().values
    if table.shape[1]<2:return [float(np.nanmean(table)),np.nan,np.nan]
    rng=np.random.default_rng(120203);rr=rng.integers(table.shape[0],size=(1000,table.shape[0])); cc=rng.integers(table.shape[1],size=(1000,table.shape[1]))
    boot=np.nanmean(table[rr[:,:,None],cc[:,None,:]],axis=(1,2))
    return [float(np.nanmean(table)),*map(float,np.quantile(boot,[.025,.975]))]
def read_syn(f):
    prefix='dualactual' if all((B/f'dualactual_seed{s}/step_level/forecast.csv').is_file() for s in SEEDS) else 'lookup'
    return pd.concat([pd.read_csv(B/f'{prefix}_seed{s}'/f) for s in SEEDS],ignore_index=True)
def main():
    rows=[];wx=[];dual=all((B/f'dualactual_seed{s}/step_level/forecast.csv').is_file() for s in SEEDS);example=B/('dualactual_seed17' if dual else 'lookup_seed17')
    def add(k,l,metric,res,**kw):rows.append(dict(domain=k,layer=l,metric=metric,mean=res[0],lo=res[1],hi=res[2],**kw))
    for nm in ('qwen06','qwen35'):
        p=pd.read_csv(B/f'weather_{nm}_patches.csv');p=p[p.logic_flips==1].copy()
        p['story']=p.id.map(lambda s:int(s.split('-')[1])%32)
        for (l,probe,edit),grp in p.groupby(['layer','probe','edit']):
            idx=['id','story','direction']
            base=grp[grp.method.isin(['related','irrelevant'])].pivot(index=idx,columns='method',values='delta_to_donor_gold').reset_index()
            rnd=grp[grp.method=='random'][idx+['seed','delta_to_donor_gold']].rename(columns=dict(delta_to_donor_gold='random'))
            bs=base.merge(rnd,on=idx)
            for other in ('irrelevant','random'):
                bs['d']=bs.related-bs[other];a=paired(bs,'story','d');add(nm,l,'patch_minus_'+other,a,probe=probe,edit=edit,unit='source story and random seed',cases=grp.id.nunique())
                wx.append(dict(model=nm,layer=l,probe=probe,edit=edit,ctrl=other,mean=a[0],lo=a[1],hi=a[2]))
    rs=read_syn('reconstruction.csv')
    for l,q in rs.groupby('layer'):
        for key in ('relative_sse','l0'):add('lookup',l,key,paired(q,'combo',key),unit='16 ordered table combinations and training seed')
    for task,file in [('token','forecast.csv'),('step','step_level/forecast.csv')]:
        s=read_syn(file); s['gain']=s.lag1_mse-s.history_mse
        for l,q in s.groupby('layer'):
            for m in ('lag1_mse','history_mse','gain'):add('lookup',l,task+'_'+m,paired(q,'combo',m),unit='16 ordered table combinations and training seed')
    at=read_syn('attention.csv')
    for (l,probe),q in at.groupby(['layer','probe']):
        for k in ('pos0_mass','hop1_mass','hop2_mass','pos0_energy_fraction'):
            piv=q.pivot(index=['seed','case','combo'],columns='checkpoint',values=k).reset_index();piv['diff']=piv.trained-piv.before
            for stage in ('before','trained','diff'):add('lookup',l,stage+'_'+k,paired(piv,'combo',stage),probe=probe,unit='16 ordered table combinations and training seed')
    meta=read(B/'natural_metadata.jsonl');features=read(B/'natural_top_features.jsonl')
    for l in (12,15):
        for domain in ('natural','weather'):
            if domain=='natural':
                recon=pd.read_csv(B/'natural_reconstruction.csv')
                if len(recon): # all conditions, grouped by original source family
                    fam={r['case']:r['family'] for r in meta};g=recon[recon.layer==l].copy();g['family']=g.id.map(fam)
                    add(domain,l,'one_minus_error_over_raw_energy',paired(g,'family','capture'),unit='source family',cases=g.id.nunique())
            else:
                e=pd.read_csv(B/'weather_qwen35_energy.csv');q=e[e.layer==l].copy();q['story']=q.id.str[-2:].astype(int)%32;q['capture']=1-(q.decision_residual_l2/q.decision_input_l2)**2
                add(domain,l,'one_minus_error_over_raw_energy',paired(q,'story','capture'),unit='source story',cases=q.id.nunique())
        arr=np.load(B/f'natural_delta_L{l}.npz')['delta'];yy=np.abs(arr[::2])-np.abs(arr[1::2])
        for r in features:
            if r['layer']!=l:continue
            df=pd.DataFrame(dict(family=[r['family'] for r in meta[::2]],d=yy[:,r['feature']]))
            add('natural',l,f"top{r['rank']}_id{r['feature']}_absdiff",paired(df,'family','d'),unit='source family; features selected on this panel')
    if (B/'natural_differential_capture.csv').exists():
        dc=pd.read_csv(B/'natural_differential_capture.csv')
        for (l,k),q in dc.groupby(['layer','variant']):
            add('natural',l,'delta_capture_'+k,paired(q,'family','delta_capture'),unit='source family',cases=q.id.nunique())
    eligible=pd.read_csv(B/'natural_screen.csv').merge(pd.DataFrame([{'id':r['id']} for r in read(B/'natural_selected.jsonl')]),on='id')
    eligible['specificity']=(eligible.orig-eligible.flip).abs()-(eligible.orig-eligible.irrel).abs()
    for name,g in eligible.groupby('corpus'):add('natural',-1,name+'_screened_specificity_nat',paired(g,'family','specificity'),unit='eligible source family')
    stat=pd.DataFrame(rows);stat.to_csv(B/'summary_metrics_ci.csv',index=False);wf=pd.DataFrame(wx)
    fig,ax=plt.subplots(2,2,figsize=(10.4,6.6),layout='constrained')
    colors=['#397d8c','#d2863a']
    ax[0,0].set_title('a   Weather edits vs equal-energy noise',loc='left')
    sub=wf[(wf.probe=='weather')&(wf.edit=='weather')&(wf.ctrl=='random')]
    labels=[f"{r.model.replace('qwen35','2B').replace('qwen06','0.6B')} L{r.layer}" for _,r in sub.iterrows()]
    ax[0,0].errorbar(sub['mean'],range(len(sub)),xerr=[sub['mean']-sub.lo,sub.hi-sub['mean']],marker='o',ls='none',color=colors[0],capsize=3);ax[0,0].set_yticks(range(len(sub)),labels);ax[0,0].axvline(0,color='#777777',lw=.8);ax[0,0].set_xlabel('Donor-oriented log odds gain (nat)')
    ax[0,1].set_title('b   Lookup at the second-hop query',loc='left')
    sub=at[at.probe=='second_hop'].groupby(['checkpoint','layer'])[['pos0_mass','hop1_mass','hop2_mass']].mean()
    labels=['Initial L13','Trained L13','Initial L15','Trained L15'];ind=np.arange(4)
    for k,(col,label,color) in enumerate([('pos0_mass','First position','#8c8e95'),('hop1_mass','Hop 1 entry',colors[0]),('hop2_mass','Hop 2 entry',colors[1])]):
        vals=[100*sub.loc[(stage,l),col] for l in (13,15) for stage in ('before','trained')]
        ax[0,1].bar(ind+(k-1)*.23,vals,width=.22,color=color,label=label)
    ax[0,1].set_xticks(ind,labels,fontsize=8);ax[0,1].set_ylabel('Attention mass (%)');ax[0,1].legend(fontsize=7,frameon=False)
    ax[1,0].set_title('c   Next-step SAE feature prediction',loc='left')
    gain=stat[(stat.domain=='lookup')&(stat.metric.isin(['step_gain','token_gain']))].copy();gain['label']=gain.metric.map({'step_gain':'Step','token_gain':'Token'})+' L'+gain.layer.astype(str)
    ax[1,0].errorbar(gain['mean'],np.arange(len(gain)),xerr=[gain['mean']-gain.lo,gain.hi-gain['mean']],marker='o',ls='none',capsize=3,color=colors[1]);ax[1,0].set_yticks(np.arange(len(gain)),gain.label);ax[1,0].axvline(0,color='gray',lw=.8);ax[1,0].set_xlabel('MSE reduction vs last observation')
    ax[1,1].set_title('d   Learned step attention, one held-out table',loc='left')
    mp=np.load(example/'step_level/map_L13_0.npz');a=mp['attention']
    names=['Table 1','Table 2','Table 3','Table 4','Query','Ask u','Model u','Ask z']
    img=ax[1,1].imshow(a,vmin=0,vmax=1,cmap='Blues',aspect='auto');ax[1,1].set_xticks(range(7),names[:7],fontsize=7,rotation=30);ax[1,1].set_yticks(range(7),names[1:],fontsize=7);ax[1,1].set_ylabel('Next target step');fig.colorbar(img,ax=ax[1,1],shrink=.7,label='Mass')
    for ext in ['pdf','png']:fig.savefig(out/('fig3_weather_lookup_sae.'+ext),dpi=300)
    plt.close(fig)
    casefiles=[]
    for i in range(3):
        records=read_case_data(example/'step_level/map_cases.json');row=records[i]
        t=np.load(example/f'map_L13_{i}.npz');a=t['attention'];tx=t['tokens'].tolist();src=evidence=[int(e) for e in t['evidence']]
        fig,axes=plt.subplots(1,2,figsize=(13,4.3),layout='constrained');axes[0].set_title(f"{row['case']} • token history (SAE L13)")
        mp=axes[0].imshow(a,aspect='auto',vmin=0,vmax=1,cmap='Blues');plt.colorbar(mp,ax=axes[0],shrink=.7)
        ticks=[t for t in range(len(tx)-1) if t%4==0 or t+1 in src];axes[0].set_xticks(ticks,[f'{t+1}:{tx[t]}' for t in ticks],fontsize=7,rotation=40);axes[0].set_xlabel('Earlier token position');axes[0].set_ylabel('Next-token target (index offset +2)')
        for v in src:axes[0].axvline(v-1,color='#dc6b31',linewidth=.8,ls='--')
        es=pd.DataFrame(row['edges']);es['source']=es.source_feature.astype(str)+' @ '+es.source_token_position.astype(str)
        mat=es.pivot_table(index='source',columns='target_feature',values='signed_grad_x_activation',fill_value=0);mat=mat.loc[mat.abs().max(axis=1).nlargest(10).index]
        v=max(1e-8,float(np.abs(mat.values).max()))
        mp=axes[1].imshow(mat.values,vmin=-v,vmax=v,cmap='RdBu_r',aspect='auto');plt.colorbar(mp,ax=axes[1],shrink=.7)
        axes[1].set_title('Input features contributing to predicted step');axes[1].set_yticks(range(len(mat)),mat.index,fontsize=7);axes[1].set_xticks(range(len(mat.columns)),mat.columns);axes[1].set_ylabel('SAE feature ID @ source token');axes[1].set_xlabel('Next-step SAE feature ID (gradient × activation)')
        for ext in ('png','pdf'):fig.savefig(B/f'case_map_{i+1}.{ext}',dpi=300)
        plt.close(fig)
    print('saved',len(rows),'comparisons',flush=True)
def read_case_data(path):return json.loads(path.read_text())
if __name__=='__main__':main()
