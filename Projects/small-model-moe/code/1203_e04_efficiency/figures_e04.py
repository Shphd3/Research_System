"""Evidence figures for the acquired-cost, retention and miniature-model comparisons."""
from pathlib import Path
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D

ROOT = Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency/results')
QSTATS=Path(os.environ.get('E04_FIGURE_STATS',ROOT))
QRAW=Path(os.environ.get('E04_FIGURE_QWEN',ROOT/'qwen'))
MC = ROOT/'micro'/'analysis'
ARMS = ['shared', 'oracle', 'gate', 'random_oracle', 'random_gate', 'readout']
NAMES = ['Shared Q/O', 'Oracle Q/O', 'Learned Q/O', 'Random · oracle load', 'Random · learned load', 'Oracle readout']
COLORS = ['#25384d', '#087e77', '#d15d32', '#7b6ab0', '#bd83aa', '#a28330']
CL = dict(zip(ARMS, COLORS))
NAME = dict(zip(ARMS, NAMES))
STYLE = dict(zip(ARMS, ['-', '-', '-', '--', '--', '-.']))
MNAME = {'G1':'Dense','G2':'Shared K/V','G3':'Oracle MLP','G4':'Oracle Q/O','G5gate':'Learned Q/O',
         'G6oracle':'Random · oracle','G6gate':'Random · learned','G1plain':'Dense · u/y only'}
MCOL = dict(zip(MNAME, ['#25384d','#327da1','#98712b','#087e77','#d15d32','#7b6ab0','#bd83aa','#919ba2']))
MSTYLE = dict(zip(MNAME, ['-', '-', '-.', '-', '-', '--', '--', ':']))
SEEDS = [17,29,43]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.4, 'axes.titlesize':11, 'axes.labelsize':9.5,
    'axes.titleweight':'bold', 'axes.titlelocation':'left', 'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#a4adb2','axes.labelcolor':'#233448', 'text.color':'#203346','xtick.color':'#425365',
    'ytick.color':'#425365','xtick.labelsize':8.4,'ytick.labelsize':8.4,'pdf.fonttype':42,'axes.axisbelow':True,
    'savefig.facecolor':'white','figure.facecolor':'white','lines.solid_capstyle':'round'})

def axis(ax, title, x='', y=''):
    ax.set_title(title, pad=9);ax.set_xlabel(x);ax.set_ylabel(y);ax.grid(axis='y',color='#e7ecee',lw=.65)
    ax.xaxis.set_major_locator(MaxNLocator(6))

def pct(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.0%}'))

def figsave(fig,name):
    fig.savefig(ROOT/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.17)
    fig.savefig(ROOT/(name+'.pdf'),bbox_inches='tight',pad_inches=.17)
    plt.close(fig)

def guide(ax, val, title=None):
    ax.axhline(val,ls=(0,(4,3)),lw=1.05,c='#495c67',zorder=0)
    if title:ax.text(.99,val,title,transform=ax.get_yaxis_transform(),ha='right',va='bottom',fontsize=8,color='#374a58')

def ribbon(ax,df,var,x,arm,alpha=.09):
    xx=df[x].to_numpy(dtype=float); yy=df[var].to_numpy(dtype=float)
    ax.fill_between(xx,df[var+'_low'].to_numpy(float),df[var+'_high'].to_numpy(float),color=CL[arm],alpha=alpha,lw=0)
    ax.plot(xx,yy,STYLE[arm],c=CL[arm],label=NAME[arm],lw=2,marker='o',ms=3)

def curve_cost():
    data=pd.read_csv(QSTATS/'qwen_learning_curve_ci.csv')
    costs=pd.read_csv(QSTATS/'qwen_threshold_costs.csv')
    ratios=pd.read_csv(QSTATS/'qwen_efficiency_ratios.csv')
    fig,ax=plt.subplots(1,3,figsize=(14.7,4.7),gridspec_kw={'width_ratios':[1,1,1.16]})
    fig.subplots_adjust(left=.055,right=.99,top=.82,bottom=.23,wspace=.48)
    fig.text(.055,.98,'Rare examples needed to follow a changed fact',fontsize=17,weight='bold',va='top')
    sample='1,024 rare questions in counterbalanced four-person dossiers' if QRAW.name=='qwen_balanced_people' else '1,024 unseen rare dossiers per seed'
    fig.text(.055,.905,'Qwen3-0.6B   /   '+sample+'   /   original and counterfactual must both be correct',size=9.8)
    for a,arms,title in zip(ax[:2],[['shared','oracle','readout','random_oracle'],['shared','gate','random_gate']],
                            ['A   Oracle routing','B   Learned routing']):
        for arm in arms:ribbon(a,data[data.arm==arm].sort_values('step'),'pair_accuracy','rare_exposures',arm)
        axis(a,title,'Rare training exposures','Both correct');pct(a);a.set_ylim(0,1.005);guide(a,.75,'75%');a.legend(loc='lower right',fontsize=7.8,frameon=False)
    a=ax[2]
    z=costs[(costs['mode']=='within_budget_throughout')&(costs.unit=='rare_exposures')].set_index('arm')
    maxdose=float(data.rare_exposures.max())
    for i,arm in enumerate(ARMS):
        rr=z.loc[arm];xx=rr.observed_cost_or_censor
        if np.isfinite(rr.high95):
            a.plot([rr.low95,rr.high95],[i,i],c=CL[arm],lw=1.6)
        elif bool(rr.observed):a.plot([rr.low95,maxdose],[i,i],':',c=CL[arm])
        a.plot(xx,i,marker='o' if rr.observed else '>',color=CL[arm],mfc=CL[arm] if rr.observed else 'white',ms=7,mew=1.4)
    axis(a,'C   First qualifying checkpoint','Rare training exposures')
    a.set_yticks(range(6),[NAME[n] for n in ARMS],fontsize=8.1);a.set_ylim(5.65,-.65);a.set_xlim(-.03*maxdose,1.06*maxdose)
    r=ratios[(ratios['mode']=='within_budget_throughout')&(ratios.unit=='rare_exposures')&(ratios.control=='shared')&(ratios.proposed=='oracle')].iloc[0]
    lbl=(f'Shared / oracle cost = {r.point_lower:.2f}×' if r.point_observed else 'Shared / oracle cost ratio is censored')
    rlo,rhi=r.ci_lower,r.ci_upper
    band=f'95% interval {rlo:.2f}–{rhi:.2f}×' if np.isfinite(rhi) else ('95% interval spans 0 to infinity' if rlo==0 else f'95% interval starts at {rlo:.2f}×; no finite upper bound')
    fig.text(.055,.08,f'{lbl} ({band}).  Open triangles mark thresholds unreached by the final checkpoint.',size=9)
    fig.text(.055,.035,'Bands show paired 95% intervals across training seeds and rule families. Panel C enforces the language budget and deployment gate at every recorded step.',size=8.2)
    figsave(fig,'fig1_qwen_data_efficiency_curves')

def routing_budget():
    data=pd.read_csv(QSTATS/'qwen_learning_curve_ci.csv')
    counts=pd.read_csv(QRAW/'routing_counts.csv')
    ent=pd.read_csv(QRAW/'routing_entropy.csv')
    base=(counts.split=='test')&(counts.arm=='gate')&(counts.distance==0)&(counts.step==600)
    entropy_filter=(ent.split=='test')&(ent.arm=='gate')&(ent.distance==0)&(ent.scope=='all')
    frontier=QSTATS/'retention_frontier_ci.csv'
    third=frontier.is_file()
    fig=plt.figure(figsize=(12.4,10.2 if third else 7.35));gs=fig.add_gridspec(3 if third else 2,6,height_ratios=[1,1.09,.95] if third else [1,1.09],left=.075,right=.98,top=.86 if third else .84,bottom=.145 if third else .12,hspace=.75,wspace=.7)
    fig.text(.065,.98,'Deterministic expert use and the language-model budget',fontsize=16.7,weight='bold',va='top')
    fig.text(.065,.916,'Three independent initializations   /   one top-1 selection rule in training and deployment',size=10)
    for i,s in enumerate(SEEDS):
        a=fig.add_subplot(gs[0,2*i:2*i+2]);c=counts[base&(counts.seed==s)].groupby(['family','leaf'])['count'].sum().unstack().to_numpy()
        mat=c/c.sum(1,keepdims=True);a.imshow(mat,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        for y in range(4):
            for x in range(4):a.text(x,y,f'{100*mat[y,x]:.0f}%',ha='center',va='center',color='white' if mat[y,x]>.55 else '#254563',fontsize=9)
        ee=ent[entropy_filter&(ent.seed==s)&(ent.step==600)].iloc[0].entropy_bits
        a.set_title(f'{chr(65+i)}   Seed {s}  ·  H = {ee:.2f} bits',fontsize=10)
        a.set_xticks(range(4),[f'L{j}' for j in range(4)]);a.set_yticks(range(4),[f'F{j}' for j in range(4)]);a.set_xlabel('Selected leaf')
        if i==0:a.set_ylabel('Rule family')
    a=fig.add_subplot(gs[1,:3]);b=fig.add_subplot(gs[1,3:])
    for s,c in zip(SEEDS,['#4f739f','#087e77','#b75a33']):
        zz=ent[entropy_filter&(ent.seed==s)].sort_values('step');a.plot(zz.step,zz.entropy_bits,marker='o',ms=3,lw=1.8,c=c,label=f'Seed {s}')
    axis(a,'D   Deterministic deployment entropy','Expert updates','Entropy (bits)');guide(a,1.5,'Required > 1.5');a.legend(frameon=False,ncol=3,fontsize=8,loc='lower right');a.set_ylim(-.04,2.08)
    for arm in ARMS:ribbon(b,data[data.arm==arm].sort_values('step'),'wiki_delta','step',arm,alpha=.04)
    by=pd.read_csv(QRAW/'wiki_by_domain.csv');by=by[(by.split=='test')&by.arm.isin(ARMS)].groupby(['step','seed','arm'])[['delta_nll_sum','n']].sum()
    peak=(by.delta_nll_sum/by.n).groupby(level='step').max()
    b.plot(peak.index,peak.values,'k:',lw=1.7,label='Largest arm–seed cost',zorder=4)
    axis(b,'E   Held-out Wikipedia','Expert updates','Change in NLL (nats/token)');guide(b,.05,'Budget +0.05');b.axhline(0,color='#c1c9cb',lw=.7)
    b.legend(frameon=False,fontsize=7.5,ncol=2)
    if third:
        f=pd.read_csv(frontier)
        for panel,arms,title in [(fig.add_subplot(gs[2,:3]),['shared','oracle','readout'],'F   Oracle and shared readers'),
                                 (fig.add_subplot(gs[2,3:]),['gate','random_gate','random_oracle'],'G   Learned and random readers')]:
            for arm in arms:
                wide=f[f.arm==arm].pivot(index='alpha',columns='metric',values='value').sort_index()
                panel.plot(wide['wiki'],wide['key'],STYLE[arm],c=CL[arm],marker='o',ms=3,lw=1.6,label=NAME[arm])
            axis(panel,title,'Change in NLL (nats/token)','Both correct');pct(panel);panel.set_ylim(0,1.03)
            panel.axvline(.05,ls=':',c='#525b66',lw=1);panel.axhline(.75,ls=':',c='#525b66',lw=1)
            panel.legend(loc='lower right',frameon=False,fontsize=7)
        fig.text(.075,.062,'F–G show the five adapter strengths at step 600. Dotted lines mark the task and language thresholds. Each curve averages three seeds.',size=8.2)
    fig.text(.075,.036,'Heatmaps use all 4,096 confirmation questions per seed at step 600. Wikipedia scores 13,824 tokens per condition against the frozen native model.',size=8.5)
    figsave(fig,'fig2_router_entropy_and_wiki_budget')

def meanline(a,df,value,arm,kind='line',only_label=False):
    z=df[df.arm==arm].groupby('step')[value].mean().sort_index()
    if z.empty:return
    a.plot(z.index,z,ls=MSTYLE[arm],lw=1.7,c=MCOL[arm],label=MNAME[arm])

def micro():
    analysis=ROOT/'micro_pilot/analysis'
    def read(name):
        table=pd.read_csv(analysis/(name+'.csv'))
        table['arm']=table.arm.str.replace('bind','',regex=False)
        return table
    cur=read('curves')
    cur=cur[(cur.scope=='val')&(cur.family==-1)]
    cache=read('fixed_doc_K')
    ca=cache[(cache.op=='K')&(~cache.centered)]
    across=read('QO_cross_layer')
    ac=across[across.la>=6]
    leaves=read('QO_cross_leaf')
    ph=read('phase_by_seed')
    weak=pd.read_csv(MC/'curves.csv')
    weak=weak[(weak.scope=='val')&(weak.family==-1)&(weak.arm=='G2')]
    fig,axs=plt.subplots(4,3,figsize=(13.45,11.75))
    fig.subplots_adjust(left=.069,right=.985,top=.87,bottom=.115,hspace=.73,wspace=.33)
    fig.text(.067,.987,'Which spectral changes accompany successful two-hop retrieval?',fontsize=16.8,weight='bold',va='top')
    fig.text(.067,.952,'10 layers, width 256, four heads   /   self-generated first hop   /   identical binding supervision across architectures',fontsize=9.8)
    handles=[Line2D([],[],color=MCOL[k],ls=MSTYLE[k],lw=2,label=MNAME[k]) for k in MNAME if k in set(cur.arm)]
    handles.append(Line2D([],[],c='#939a9d',ls=':',lw=1.8,label='G2 · earlier course'))
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.059,.935),ncol=8,frameon=False,fontsize=8.2,handlelength=1.6)
    selected=['G1','G2','G4','G5gate']
    for i,(key,subset,title) in enumerate([('u','high','A   High-frequency · first hop'),('dual','high','B   High-frequency · paired edit'),('dual','rare','C   Rare · paired edit')]):
        a=axs[0,i]
        for arm in MNAME:
            if arm in set(cur.arm):meanline(a,cur[cur.group==subset],key,arm)
        old=weak[weak.group==subset].groupby('step')[key].mean()
        if len(old):a.plot(old.index,old,ls=':',c='#939a9d',lw=1.6)
        axis(a,title,'Updates','Accuracy');pct(a);a.set_ylim(0,1.04)
        if key=='dual':guide(a,.8 if subset=='high' else .75,'80%' if subset=='high' else '75%')
    updates=[]
    for group in sorted((ROOT/'micro_pilot').glob('*bind_*')):
        if not (group/'complete.json').is_file():continue
        name=group.name.split('bind_')[0]
        block=pd.read_csv(group/'updates.csv',usecols=['step','lm','grad_norm'])
        block['arm']=name;block['window']=((block.step-1)//25+1)*25
        g=block.groupby(['arm','window'])
        updates.append(pd.concat([g.lm.median().rename('lm'),g.grad_norm.quantile(.9).rename('grad_norm')],axis=1).reset_index().rename(columns={'window':'step'}))
    update=pd.concat(updates)
    for i,(key,title,y) in enumerate([('lm','D   Language loss','Median u/y NLL (nats)'),('grad_norm','E   Gradient norm','90th percentile before clipping')]):
        a=axs[1,i]
        for arm in selected:meanline(a,update,key,arm)
        axis(a,title,'Updates',y);a.set_yscale('symlog',linthresh=.03)
    a=axs[1,2]
    p=read('phase_windows')
    for arm in selected:meanline(a,p,'overlap8',arm)
    axis(a,'F   K basis overlap','Updates','Top-8, previous snapshot')
    for i,(metric,title,y) in enumerate([('top1','G   K concentration','Top-1 energy'),('erank_energy','H   K effective rank','Entropy rank (squared spectrum)'),('angle_previous','I   K basis rotation','Angle to previous snapshot (°)')]):
        a=axs[2,i]
        for arm in selected:meanline(a,ca,metric,arm)
        axis(a,title,'Updates',y)
        if metric=='top1':pct(a)
    for i,op in enumerate(['Q','O']):
        a=axs[3,i]
        for arm in selected:meanline(a,ac[ac.op==op],'overlap16',arm)
        axis(a,f"{'JK'[i]}   Across consumer layers · {op}",'Updates','Mean top-16 overlap')
    a=axs[3,2]
    for arm in ['G4','G5gate','G6oracle','G6gate']:meanline(a,leaves,'overlap16',arm)
    axis(a,'L   Across expert leaves · Q/O','Updates','Mean subspace overlap')
    for a in axs.flat:
        a.set_xlim(0,2000);a.set_xticks([0,500,1000,1500,2000])
    for a in axs[1:].flat:a.axvspan(550,650,color='#aebcc3',alpha=.18,zorder=-1)
    n=int(ph.final_gate.sum());total=len(ph);num=int((ph.unforced_joint>0).sum())
    fig.text(.067,.059,f'{n}/{total} model–seed pairs met the 80% retrieval gate. {num}/{total} showed a joint event outside curriculum changes under the prespecified rule.',size=9)
    fig.text(.067,.037,'Shading marks the earlier YOCO study’s 550–650 window. Spectra exclude the first token. Dense contributes its own layer-5 K. Panels D–E summarize 25-step windows.',size=8.5)
    figsave(fig,'fig3_micro_hop1_and_yoco_phase')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--figure',choices=['one','two','three','all'],default='all')
    a=p.parse_args().figure
    for key,fn in [('one',curve_cost),('two',routing_budget),('three',micro)]:
        if a in ('all',key):fn()
