"""Plot paired experimental arms and all available seed replicates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from decision_metrics import ROOT, DEST, load, files, SEEDS
def panel(ax, groups, labels, title, colors):
    vals=[]
    for g in groups:
        t=[]
        for seed in SEEDS:
            if not files(g,seed).exists():return False
            d=load(g,seed);t.append(100*d['tie_acc'][d['freq']==1].mean())
        vals.append(t)
    vals=np.array(vals)
    ax.axhline(25,ls='--',lw=.9,c='#6e7580',zorder=0)
    for seed in range(3):
        ax.plot(np.arange(len(groups)),vals[:,seed],color='#b9bfc3',lw=.9,alpha=.8,zorder=1)
    for i,g in enumerate(groups):
        ax.scatter([i]*3,vals[i],facecolor='white',edgecolor=colors[i],lw=1.2,s=35,zorder=3)
        y=vals[i].mean()
        ax.scatter(i,y,marker='D',c=colors[i],s=42,zorder=4)
        ax.annotate(f'{y:.1f}%',(i,vals[i].max()),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9,color=colors[i],weight='bold')
    ax.set_xticks(range(len(labels)),labels,fontsize=9);ax.set_title(title,loc='left',fontsize=12,weight='bold')
    ax.set_xlim(-.42,len(labels)-.58);ax.set_ylim(0,104)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',lw=.5,alpha=.22)
    return True
def main():
    fig,axes=plt.subplots(1,2,figsize=(8.8,4),sharey=True)
    colors=['#34576a','#14695f','#8b4e29','#6851a2']
    a=panel(axes[0],['random_hint','oracle_hint','feature','sae_feature'],['Random\n+ hint','True family\n+ hint','Activation\nclusters','SAE\nclusters'],'A   Two lookups required',colors)
    b=panel(axes[1],['random_hint_endpoint','oracle_hint_endpoint','readout_hint_endpoint'],['Random\nQ/V experts','True family\nQ/V experts','True family\nreadout experts'],'B   Endpoint and family hint supplied',colors[:3])
    axes[0].set_ylabel('Rare-combination test accuracy (%)')
    fig.text(.09,.038,'Open circles: paired seeds (17, 29, 43).  Diamonds: seed means.  Dashed line: 25% chance.  Ties receive fractional credit.',fontsize=8.3,color='#444')
    fig.subplots_adjust(left=.084,right=.98,bottom=.235,top=.87,wspace=.11)
    if a and b:
        for fmt in ('png','pdf'):fig.savefig(DEST/f'training_verdict.{fmt}',dpi=300,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__': main()
