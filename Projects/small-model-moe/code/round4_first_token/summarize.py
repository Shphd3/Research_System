from prepare import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
CORE={'name','noun','property','verb','function'}
def read(f):return pd.read_csv(OUT/f,keep_default_na=False)
def interval(v):
    x=np.asarray(v,dtype=float);draw=np.random.default_rng(4311).choice(x,(1000,len(x)))
    return [float(np.median(x)),*np.quantile(np.median(draw,axis=1),[.025,.975]).tolist()]
def main():
    summary=[];bytoken=[];flags=[]
    for m in MODELS:
        d=read(m+'_swap.csv')
        for s in SOURCES:
            base=d[(d.condition=='ordinary')&(d.basis==s)]
            ids=sorted(base[base.category.isin(CORE)].token_id.unique())
            assert len(ids)==30 and len(base)==2*45**2
            sub=base[base.token_id.isin(ids)&base.partner_id.isin(ids)&(base.token_id!=base.partner_id)]
            g=sub.groupby(['token','position'])[['energy','total_energy','fraction']].median().unstack()
            for col in ('energy','total_energy'):
                ratio=g[col][0]/g[col][1]
                med,lo,hi=interval(ratio)
                summary.append(dict(model=m,ref=s,quantity=col,n=len(g),n_first_larger=int((ratio>1).sum()),first=g[col][0].median(),second=g[col][1].median(),median_ratio=med,lo=lo,hi=hi))
            for tok in g.index:bytoken.append(dict(model=m,ref=s,token=tok,energy_first=g.loc[tok,('energy',0)],energy_second=g.loc[tok,('energy',1)],ratio=g.loc[tok,('energy',0)]/g.loc[tok,('energy',1)],fraction_first=g.loc[tok,('fraction',0)],fraction_second=g.loc[tok,('fraction',1)]))
            orig=read(m+'_natural.csv')
            n=orig[(orig.basis==s)&(orig.condition=='original')&(orig.position==0)]
            ref=next(c for c in json.loads((OUT/'pca_replay.json').read_text()) if c['corpus']==s and c['model']==m)
            flags.append(dict(model=m,basis=s,heldout_first_id=n.token_id.unique().tolist(),reference_first_id=ref['position_zero_ids'],relative_difference=float(abs(n.energy.median()/ref['first_energy']-1))))
    pd.DataFrame(summary).to_csv(OUT/'position_summary.csv',index=False)
    bytoken=pd.DataFrame(bytoken);bytoken.to_csv(OUT/'by_token.csv',index=False)
    windows=read('mask_windows.csv');win=windows[windows.position==1].groupby('masked_layers').energy.median()
    channel=read('channel_groups.csv');held=channel[channel.group=='top']
    path=read('path_check.csv')
    path.groupby('condition')[['energy','top8_signed_write']].median().to_csv(OUT/'path_summary.csv')
    energy_sham=read('matched_energy_eight_channels.csv')
    assert energy_sham.max_relative_norm_error.max()<.005
    assert all(np.isfinite(z) for z in bytoken.ratio)
    assert all(x['relative_difference']<.025 for x in flags)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(11.25,3.65),layout='constrained')
    ax=axes[0]
    for i,m in enumerate(MODELS):
        vals=bytoken[(bytoken.model==m)&(bytoken.ref=='proofwriter')].ratio
        ax.scatter(i+np.linspace(-.18,.18,len(vals)),vals.sort_values(),s=13,color=['#007c80','#ac553b'][i],alpha=.67)
        ax.plot([i-.23,i+.23],[np.median(vals)]*2,color='black',lw=2)
    ax.axhline(1,c='#818689',ls=':',lw=1);ax.set_xticks([0,1],['0.6B · L13','2B · L12']);ax.set_xlim(-.5,1.5);ax.set_yscale('log');ax.set_ylabel('First / second PC1 energy');ax.set_title('Same token, swapped position',loc='left',fontsize=11)
    ax=axes[1];d=read('qwen06_swap.csv');pair=d[(d.basis=='proofwriter')&(d.condition=='ordinary')]
    def scene(a,b):
        return [float(pair[(pair.token==tok)&(pair.partner==other)&(pair.position==j)].energy.iloc[0]) for j,(tok,other) in enumerate(((a,b),(b,a)))]
    for j,(a,b) in enumerate([('Alice','Bob'),('Bob','Alice'),('Alice','Alice')]):
        vals=scene(a,b);ax.plot([j-.12,j+.12],vals,c='#aeb8ba',lw=1.1)
        ax.scatter(j-.12,vals[0],c='#007c80',s=37,label='First token' if j==0 else None)
        ax.scatter(j+.12,vals[1],c='#ad5738',s=37,marker='s',label='Second token' if j==0 else None)
    ax.set_xticks(range(3),['Alice, Bob','Bob, Alice','Alice, Alice'],fontsize=8);ax.legend(frameon=False,fontsize=8,loc='center right');ax.set_yscale('log');ax.set_ylim(700,1.3e8);ax.set_ylabel('PC1 energy · 0.6B');ax.set_title('Repeating the first token',loc='left',fontsize=11)
    ax=axes[2];names=['Intact','Mask L0','Mask L0\n+ mute 8','Copy 8\nat L2']
    vals=[path[path.condition==k].energy.median() for k in ('ordinary','block_L0','block_L0_mute_top8')]+[held[(held['size']==8)&(held.action=='copy')&(held.pos==1)].energy.median()]
    ax.bar(range(4),vals,bottom=0,color=['#738186','#007c80','#738186','#007c80'],width=.65);ax.set_xticks(range(4),names,fontsize=8);ax.set_yscale('log');ax.set_ylim(700,1.3e8);ax.set_ylabel('Second-token PC1 energy · 0.6B');ax.set_title('Intervening on the early pathway',loc='left',fontsize=11)
    for ax in axes:ax.grid(axis='y',alpha=.16)
    fig.suptitle('An ordinary token can acquire the sequence-start activation',fontweight='bold',x=.01,ha='left')
    for ext in ('png','pdf'):fig.savefig(OUT/f'first_token_mechanism.{ext}',dpi=300)
    plt.close(fig)
    (OUT/'validation.json').write_text(json.dumps(dict(archive_replay=flags,models=list(MODELS),ordinary_token_types=30,all_conditions_id_types=45,ordered_pairs_per_model=2025,holdout_channel_tokens=15,control_residual_norm_max_relative_error=float(energy_sham.max_relative_norm_error.max()),layer_indexing='zero-based post-block residual'),indent=2))
if __name__=='__main__':main()
