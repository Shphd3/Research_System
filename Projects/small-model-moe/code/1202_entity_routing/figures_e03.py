"""Figures 1–3, computed from completed paired-seed E03 runs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from data_panel import ROOT

RESULTS = ROOT.parent / 'results'
MICRO = RESULTS / 'micro'
SEEDS = (17, 29, 43)
ARMS = ('G1','G2','G3','G4','G4free','G5gate','G5cluster','G6oracle','G6gate','G6cluster')
TITLE = dict(zip(ARMS, ('Dense','Shared KV','Final readout','Oracle Q/O','Oracle, no penalty',
                       'Learned gate','Warm clusters','Random (oracle load)','Random (gate load)','Random (cluster load)')))
COL = dict(zip(ARMS, ('#23334a','#7a566b','#df8039','#136f75','#85b3a3','#2855a5',
                     '#aa4878','#8993a3','#9d9fbf','#a89f97')))
FREQ = {'high':'Frequent wording  ·  16 parts','rare':'Rare wording  ·  1 part'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#243246','text.color':'#172539',
                     'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlepad':8,
                     'savefig.facecolor':'white','figure.facecolor':'white'})



def finish(fig, name):
    fig.savefig(RESULTS / (name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.17)
    fig.savefig(RESULTS / (name+'.pdf'),bbox_inches='tight',pad_inches=.17)
    plt.close(fig)


def percentage(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda z,_:f'{z:.0%}'))


def curve(arm,group):
    values=pd.read_csv(MICRO/'analysis/validation_curves_paired.csv')
    part=values[(values.arm==arm)&(values.group==group)].sort_values('step')
    if len(part)!=21:raise ValueError(f'Incomplete validation checkpoints for {arm} {group}')
    return part.prefix_tokens_mean.to_numpy()/1e6,part['mean'].to_numpy(),part[['lo','hi']].to_numpy().T


def draw_curves(ax,arms,group):
    minimum,maximum=1.,0.
    for a in arms:
        t,m,ci=curve(a,group)
        minimum=min(minimum,np.min(ci[0])); maximum=max(maximum,np.max(ci[1]))
        ax.plot(t,m,color=COL[a],lw=1.85,ls='--' if a.startswith('G6') else '-',label=TITLE[a])
        if a in ('G4','G5gate'):
            ax.fill_between(t,ci[0],ci[1],color=COL[a],alpha=.09,linewidth=0)
    if maximum>=.65:
        ax.axhline(.7,lw=.85,color='#6b7781',ls=':')
        ymin,ymax=0,1.025
    else:
        ymin=min(.19,minimum-.015)
        ymax=max(.31,maximum+.015)
    ax.axhline(.25,lw=1.0,color='#7c8894',ls=':')
    ax.set(xlabel='Training prefix tokens (millions)',ylabel='Validation accuracy',ylim=(ymin,ymax))
    ax.grid(axis='y',alpha=.15);percentage(ax)
    ax.legend(fontsize=7.5,frameon=False,ncol=2,loc='lower left',borderaxespad=.45)


def learning():
    f,ax=plt.subplots(2,2,figsize=(11,9),layout='constrained')
    f.suptitle('Learning to retrieve through an entity relation',fontsize=19,fontweight='bold')
    primary=('G1','G2','G3','G4')
    for k,(g,t) in enumerate(FREQ.items()):
        ax[0,k].set_title(chr(65+k)+'   '+t,loc='left')
        draw_curves(ax[0,k],primary,g)
    ax[1,0].set_title('C   Who chooses the expert on rare queries?',loc='left')
    draw_curves(ax[1,0],('G4','G5gate','G5cluster','G6gate','G6cluster'),'rare')
    th=pd.read_csv(MICRO/'analysis/threshold_by_seed.csv')
    a=ax[1,1]
    for j,arm in enumerate(ARMS):
        sub=th.query('arm==@arm').sort_values('seed')
        for i,row in enumerate(sub.itertuples()):
            hit=np.isfinite(row.first_tokens)
            x=(row.first_tokens if hit else row.last_tokens)/1e6
            a.scatter(x,j+(i-1)*.17,marker='o' if hit else '>',facecolor=COL[arm] if hit else 'white',
                      edgecolor=COL[arm],linewidth=1.15,s=25,zorder=3)
    a.set_xlim(0,float(th.last_tokens.max())/1e6*1.075)
    a.set_yticks(range(len(ARMS)),[TITLE[x] for x in ARMS],fontsize=8);a.invert_yaxis()
    a.grid(axis='x',alpha=.2);a.set_xlabel('Training prefix tokens (millions)')
    a.set_title('D   First observed 70% rare accuracy',loc='left')
    a.text(0,-.17,'Each mark is one seed. Open triangles reached the budget below target.',
           transform=a.transAxes,fontsize=7.2,wrap=True)
    finish(f,'fig1_micro_learning_efficiency')


def dynamics():
    data=pd.read_csv(MICRO/'analysis/spectra_by_seed.csv',low_memory=False)
    cache=data.query("measurement=='cache' and layer==5 and op=='K'").copy()
    cache=cache[cache['centered'].astype(str).eq('False')]
    leaf=data.query("measurement=='leaf'").groupby(['arm','step','seed'],as_index=False).overlap16.mean()
    f,axes=plt.subplots(3,2,figsize=(11,10.3),layout='constrained')
    f.suptitle('Shared-cache geometry during two-hop training',fontsize=19,fontweight='bold')
    primary=('G1','G2','G4','G4free')
    def trace(ax,table,col,arms):
        for a in arms:
            means=table[table.arm==a].groupby(['step','seed'])[col].mean().unstack('seed').sort_index()
            xx=means.index.to_numpy();y=means.to_numpy()
            ax.plot(xx,np.mean(y,axis=1),color=COL[a],lw=1.6,label=TITLE[a])
            ax.fill_between(xx,np.min(y,axis=1),np.max(y,axis=1),color=COL[a],alpha=.07,linewidth=0)
        ax.axvspan(550,650,alpha=.09,color='#7f8996');ax.grid(axis='y',alpha=.15)
        ax.set_xlabel('Optimizer update')
    for nn,(col,title,ylabel) in enumerate((
        ('top1','A   Dominant K direction','Top-1 squared energy'),
        ('erank_energy','B   K effective rank','Entropy rank of squared energy'),
        ('overlap8_previous','C   K subspace stability','Top-8 overlap with previous checkpoint'))):
        a=axes.flat[nn];trace(a,cache,col,primary);a.set_title(title,loc='left');a.set_ylabel(ylabel)
    percentage(axes[0,0])
    a=axes[1,1];trace(a,leaf,'overlap16',('G4','G4free','G5gate'))
    a.axhline(16/256,color='#495363',ls=':',lw=1);a.set_title('D   Q/O directions across expert leaves',loc='left')
    a.set_ylabel('Mean squared subspace overlap')
    updates=[]
    for arm in primary:
        for seed in SEEDS:
            steps=pd.read_csv(MICRO/f'{arm}_{seed}/updates.csv')
            steps['step']=((steps.step-1)//25+1)*25
            med=steps.groupby('step',as_index=False).agg(loss=('lm','median'),grad=('grad_norm','median'))
            updates.append(med.assign(arm=arm,seed=seed))
    u=pd.concat(updates)
    for a,col,title,ylabel in ((axes[2,0],'loss','E   Answer prediction loss','Cross-entropy (nat)'),
                           (axes[2,1],'grad','F   Gradient norm','Pre-clipping norm')):
        trace(a,u,col,primary);a.set_title(title,loc='left');a.set_ylabel(ylabel)
    axes[0,0].legend(frameon=False,fontsize=8,ncol=2)
    axes[1,1].legend(frameon=False,fontsize=8)
    f.supxlabel('Dense uses its own L5 cache. Bands span the three seeds; shading marks the separate YOCO experiment’s 550–650 interval.',fontsize=9)
    finish(f,'fig2_yoco_spectral_dynamics')


def routes():
    tab=pd.read_csv(MICRO/'analysis/route_confusion_train_aligned.csv')
    f,axes=plt.subplots(2,4,figsize=(14.0,7.0),layout='constrained')
    f.suptitle('Where common and rare questions are routed',fontsize=19,fontweight='bold')
    for j,arm in enumerate(('G5gate','G5cluster','G6gate')):
        for i,g in enumerate(('high','rare')):
            a=axes[i,j];v=tab[(tab.arm==arm)&(tab.group==g)]
            matrix=v.pivot_table(values='n',index='family',columns='assigned_family',aggfunc='sum').reindex(index=range(4),columns=range(4),fill_value=0).fillna(0).to_numpy(dtype=float)
            matrix/=matrix.sum(1,keepdims=True)
            a.imshow(matrix,cmap='Blues',vmin=0,vmax=1,aspect='equal')
            for iy,ix in np.ndindex(4,4):
                a.text(ix,iy,f'{100*matrix[iy,ix]:.0f}',ha='center',va='center',color='white' if matrix[iy,ix]>.57 else '#173450',fontsize=10)
            a.set_xticks(range(4),['F0','F1','F2','F3']);a.set_yticks(range(4),['Weather','Route','Hazard','Access'] if j==0 else ['', '', '', ''])
            a.tick_params(length=0);a.set_title(TITLE[arm]+'  ·  '+('frequent' if i==0 else 'rare'),fontsize=11)
            if j==0:a.set_ylabel('True retrieval family')
            if i==1:a.set_xlabel('Leaf aligned on training families')
    with np.load(RESULTS/'qwen'/'experts_17'/'d0_orig.npz') as record:
        qf=record['family_id']; qfreq=record['frequency']; qleaf=record['gate__route']
    for i,frequency in enumerate((16,1)):
        a=axes[i,3]; matrix=np.zeros((4,4),int); mask=qfreq==frequency
        np.add.at(matrix,(qf[mask],qleaf[mask]),1)
        prob=matrix/matrix.sum(1,keepdims=True)
        a.imshow(prob,cmap='Blues',vmin=0,vmax=1,aspect='equal')
        for iy,ix in np.ndindex(4,4):
            a.text(ix,iy,f'{100*prob[iy,ix]:.0f}',ha='center',va='center',color='white' if prob[iy,ix]>.57 else '#173450',fontsize=10)
        a.set_xticks(range(4),['L0','L1','L2','L3']);a.set_yticks(range(4),['','','','']);a.tick_params(length=0)
        a.set_title('Qwen gate  ·  '+('frequent' if i==0 else 'rare'),fontsize=11)
        if i==1:a.set_xlabel('Actual expert ID (seed 17)')
    f.supxlabel('Percent within each family. First three columns: micro decoder, leaf IDs aligned on frequent training data. Qwen uses one leaf per seed (L1, L0, L0).',fontsize=9)
    finish(f,'fig3_routing_heatmaps')


if __name__=='__main__':
    learning()
    dynamics()
    routes()
