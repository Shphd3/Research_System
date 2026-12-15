from analysis import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'axes.titleweight':'bold'})
MODELS={'qwen06':'Qwen3 · 0.6B','qwen35':'Qwen3.5 · 2B'}
COL={'qwen06':'#136b78','qwen35':'#ad552f'}
def save(fig,key):
    for ext in ('png','pdf'):fig.savefig(OUT/(key+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def dot(ax,x,mean,lo,hi,color,shape='o'):
    if np.isfinite(mean):ax.errorbar(x,mean,yerr=[[max(0,mean-lo)],[max(0,hi-mean)]],fmt=shape,ms=5,c=color,elinewidth=1.3,capsize=3,zorder=4)
def main():
    met=frame('bootstrap_metrics');raw=frame('case_metrics')
    def fetch(m,c,g,k):
        d=met[(met.model==m)&(met.corpus==c)&(met.group==g)&(met.metric==k)].iloc[0];return d.estimate,d.ci_low,d.ci_high
    old=pd.read_csv(OLD/'joint_head_bootstrap.csv');spec=pd.read_csv(OLD/'spectral_patches.csv');v=content(OLD/'proofwriter_verified.jsonl')
    ids={r['id'] for r in v if r['group']=='wrong'}
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.7),layout='constrained',sharey=True)
    for ax,(m,name) in zip(axs,MODELS.items()):
        labels=['R2 heads\nlexical-rich','R2 heads\nzero overlap','R3 heads\nzero overlap']
        entries=[]
        for k in ('core_recovery','random_recovery'):
            z=old[(old.model==m)&(old.group=='wrong')&(old.metric==k)].iloc[0];entries.append((0,k.startswith('random'),[z['mean'],z.ci_low,z.ci_high]))
        for x,k in [(1,'old'),(2,'new')]:
            for suffix in ('','rand'):entries.append((x,bool(suffix),fetch(m,'proof','wrong',k+suffix)))
        if m=='qwen06':
            labels+=['OV 30%\nlexical-rich','OV 30%\nzero overlap']
            z=spec[(spec.model==m)&spec.id.isin(ids)&(spec.operator=='OV')&(spec.cut==30)&(spec.spec=='top')&(spec.layer==-1)]
            for ctrl,tag in [(False,'spectrum'),(True,'random')]:
                # The released control field labels the matched random subspace.
                zz=z[z.direction_type==tag]
                est=boots(zz.recovery,zz.family)[:3]
                entries.extend([(3,ctrl,est),(4,ctrl,fetch(m,'proof','wrong','ovrand' if ctrl else 'ov'))])
        for x,ctrl,stats in entries:dot(ax,x+(.11 if ctrl else -.11),*(np.asarray(stats)*100),'#838b8e' if ctrl else COL[m],'s' if ctrl else 'o')
        nh=int(old[(old.model==m)&(old.group=='wrong')&(old.metric=='core_recovery')].n.iloc[0]);nn=int(raw[(raw.model==m)&(raw.corpus=='proof')&raw.actual_wrong].eligible.sum())
        labels=[t+'\nn = '+str(nh if i in (0,3) else nn) for i,t in enumerate(labels)]
        ax.set_xticks(range(len(labels)),labels,fontsize=8);ax.set_title(name,loc='left');ax.axhline(0,color='#9da4a5',lw=.7);ax.grid(axis='y',alpha=.16)
    axs[0].set_ylabel('Bidirectional effect recovered (%)')
    handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor='#136b78',markeredgecolor='#136b78',label='Selected circuit'),Line2D([0],[0],marker='s',color='none',markerfacecolor='#838b8e',markeredgecolor='#838b8e',label='Matched random control')]
    axs[-1].legend(handles=handles,frameon=False,fontsize=8)
    fig.suptitle('Do the same heads transfer premise edits without lexical overlap?',x=.01,ha='left',fontweight='bold')
    save(fig,'fig1_lexical_vs_nonlexical_heads')
    traj=frame('layer_trajectories');patch=frame('module_patches')
    fig,axs=plt.subplots(4,2,figsize=(10,8.1),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
    for (ax,hx),(m,src) in zip(axs,[(m,s) for m in MODELS for s in ('history','proof')]):
        z=traj[(traj.model==m)&(traj.corpus==src)&(traj.group=='wrong')].groupby('layer').mean(numeric_only=True)
        layers=z.index.to_numpy();x=layers
        net=z.attn_orig.to_numpy()+z.mlp_orig.to_numpy()
        initial=z.lens_orig.iloc[-1]-net.sum()
        base=initial+np.r_[0,np.cumsum(net[:-1])]
        ax.bar(x-.19,z.attn_orig,.37,bottom=base,color='#4b9b99',label='Mixer write')
        ax.bar(x+.19,z.mlp_orig,.37,bottom=base+z.attn_orig,color='#c5774b',label='MLP write')
        ax.plot(x,z.lens_orig,linewidth=1.2,c='#27343d',label='Original lens')
        ax.plot(x,z.premise_lens,linewidth=1.0,c='#805394',ls='--',label='Original − flip lens')
        ax.axhline(0,lw=.6,color='#888');ax.set_ylabel('Gold margin (nat)');ax.set_title(MODELS[m]+'   /   '+('R2 original errors' if src=='history' else 'R3 zero-overlap errors'),loc='left',fontsize=9)
        z=patch[(patch.model==m)&(patch.corpus==src)&(patch.group=='wrong')].copy();z['kind']=np.where(z.module=='mlp','MLP','Mixer')
        mat=z.groupby(['kind','layer']).recovery.mean().unstack().loc[['Mixer','MLP']].values
        im=hx.imshow(mat,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest')
        picked=raw[(raw.model==m)&(raw.corpus==src)&raw.actual_wrong].layer.dropna().mode()
        if len(picked):
            target=int(picked.iloc[0]);ax.axvline(target,color='#75467f',ls=':',lw=1.1);hx.axvline(target,color='#40234a',ls=':',lw=1.3)
        hx.set_yticks([0,1],['Mixer','MLP']);hx.set_xticks(layers[::4]);ax.set_xticks(layers[::4])
    axs[0,0].legend(fontsize=6.5,ncol=2,frameon=False,loc='best');axs[0,1].set_title('Bidirectional patch recovery',loc='left',fontsize=9)
    for ax in axs[-1]:ax.set_xlabel('Layer (zero-based)')
    fig.colorbar(im,ax=axs[:,1],shrink=.65,label='Fraction of total flip effect',extend='both')
    fig.suptitle('Where does the original gold margin change?',x=.01,ha='left',fontweight='bold');save(fig,'fig2_layerwise_attn_mlp_trace')
    fig,axs=plt.subplots(1,3,figsize=(10.4,3.8),layout='constrained')
    for ax,field,unit in zip(axs[:2],['flip','gain'],['Decisions rescued (%)','Gold margin gain (nat)']):
        for i,(src,m) in enumerate([(s,m) for s in ('history','proof') for m in MODELS]):
            for shift,k in [(-.11,'rescue'),(.11,'sham')]:
                est=np.array(fetch(m,src,'wrong',k+'_'+field))*(100 if field=='flip' else 1)
                dot(ax,i+shift,*est,COL[m] if k=='rescue' else '#838b8e','o' if k=='rescue' else 's')
        ax.set_xticks(range(4),['R2\n0.6B','R2\n2B','R3\n0.6B','R3\n2B']);ax.set_ylabel(unit);ax.axhline(0,lw=.7,c='#999');ax.grid(axis='y',alpha=.16)
    axs[0].set_title('Answer flips',loc='left');axs[1].set_title('Margin shift',loc='left')
    ax=axs[2]
    for i,m in enumerate(MODELS):
        key=json.loads((OUT/f'gate_{m}.json').read_text())['primary']
        for j,(k,r) in enumerate([(key,key+'rand'),('layer_recovery','layer_random')]):
            for d,t in [(-.1,k),(.1,r)]:dot(ax,i*2+j+d,*(np.asarray(fetch(m,'natural','wrong',t))*100),COL[m] if t==k else '#838b8e','o' if t==k else 's')
    for i,m in enumerate(MODELS):
        if not int(raw[(raw.model==m)&(raw.corpus=='natural')&raw.actual_wrong].eligible.sum()):ax.text(i*2+.5,.5,'No eligible\nflip effects',ha='center',va='center',transform=ax.get_xaxis_transform(),size=8,color='#5a6569')
    ax.set_xticks(range(4),['Heads\n0.6B','Layer\n0.6B','Heads\n2B, n=3','Layer\n2B, n=3']);ax.set_title('Natural transfer · BF16',loc='left');ax.text(.02,.96,'Matched FP32: no eligible effects',transform=ax.transAxes,va='top',fontsize=7,color='#494f53');ax.set_ylabel('Effect recovered (%)');ax.axhline(0,c='#999',lw=.7);ax.grid(axis='y',alpha=.16)
    axs[1].legend(handles=handles,frameon=False,fontsize=7)
    fig.suptitle('Does intervening on the downstream module rescue errors?',x=.01,ha='left',fontweight='bold');save(fig,'fig3_downstream_rescue_and_ot')
if __name__=='__main__':main()
