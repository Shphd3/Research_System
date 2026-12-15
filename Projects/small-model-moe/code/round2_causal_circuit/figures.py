"""Build the three English Round 2 figures from the archived paired summaries."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

from proof_cases import BASE, OUT


NAMES = {'qwen06':'Qwen3-0.6B-Base','qwen35':'Qwen3.5-2B-Base'}
TEAL = '#177c82'
PLUM = '#8b4c73'
GRAY = '#78909c'
INK = '#23364b'
GOLD = '#c58024'


def csv_rows(name):
    path = OUT/name
    if not path.exists():
        return []
    return list(csv.DictReader(path.open()))


def ci_point(ax, x, y, low, high, *, horizontal=False, color=TEAL, label=None, marker='o'):
    if low is not None and high is not None:
        errors = [[max(0, (x if horizontal else y)-low)], [max(0, high-(x if horizontal else y))]]
        ax.errorbar(x, y, xerr=errors if horizontal else None,
                    yerr=None if horizontal else errors, fmt=marker, color=color, capsize=3,
                    linewidth=1.25, markersize=4.3, label=label, zorder=3)
    else:
        ax.plot(x, y, marker=marker, color=color, label=label)


def triplet(row, scale=1):
    return tuple(scale*float(row[x]) if row[x] else None for x in ('mean','ci_low','ci_high'))


def save(fig, filename):
    for suffix in ('png','pdf'):
        fig.savefig(OUT/f'{filename}.{suffix}',dpi=300,facecolor='white',bbox_inches='tight',pad_inches=.18)
    plt.close(fig)


def premise():
    rows = csv_rows('premise_sensitivity.csv')
    fig, ax = plt.subplots(2,2,figsize=(9.1,6.2),layout='constrained')
    color = {'Type I':TEAL,'Type II':PLUM,'weak_positive':GOLD,'reference':GRAY}
    rng = np.random.default_rng(31)
    for col, m in enumerate(BASE):
        a,b = ax[:,col]
        z = [r for r in rows if r['model']==m]
        cutoff = float(z[0]['cutoff'])
        mn = 0
        for r in z:
            d,f,c = [float(r[k]) for k in ('orig_delta','flip_premise_delta','irrelevant_ctrl_delta')]
            x,y = abs(d-c),abs(d-f)
            mn = max(mn,x,y)
            a.scatter(x,y,color=color[r['type']],s=14,alpha=.8,edgecolors='none')
            group = 0 if r['group']=='wrong' else 1
            b.scatter(group+rng.uniform(-.19,.19),float(r['sensitivity']),color=color[r['type']],s=15,alpha=.85,
                      edgecolors='none')
        a.plot([0,mn],[0,mn],linestyle='--',color=GRAY,lw=.8)
        a.set_title(NAMES[m],loc='left',fontweight='bold')
        a.set(xlabel='Absolute change after irrelevant edit (nat)',
              ylabel='Absolute change after premise flip (nat)')
        b.axhline(0,color=GRAY,lw=.8)
        b.axhline(max(cutoff,0),color=GOLD,lw=.85,ls=':')
        counts = {g:sum(r['group']==g for r in z) for g in ('wrong','correct')}
        b.set(xticks=[0,1],xticklabels=[f'Joint-error sites (n={counts["wrong"]})',
                                      f'Correct sites (n={counts["correct"]})'],xlim=(-.48,1.48),
              ylabel='Premise sensitivity S (nat)')
    labels = {'weak_positive':'Weak positive','reference':'Correct reference'}
    ax[0,0].legend(handles=[Line2D([0],[0],marker='o',ls='',color=c,label=labels.get(name,name))
                            for name,c in color.items()],loc='upper left',ncol=2,frameon=False,fontsize=8)
    fig.suptitle('A premise flip and an irrelevant edit need not move answer odds equally',fontsize=13,fontweight='bold')
    save(fig,'fig1_premise_flip_sensitivity')


def heads():
    raw = csv_rows('head_patches.csv')
    specs = csv_rows('spectral_bootstrap.csv')
    fig, axes = plt.subplots(2,2,figsize=(11,6.4),width_ratios=(1.44,1),layout='constrained')
    cut_positions = np.arange(6)
    labels = ['10 / top','10 / rest','20 / top','20 / rest','30 / top','30 / rest']
    for k,m in enumerate(BASE):
        a,b = axes[k]
        data = [r for r in raw if r['model']==m and r['recovery']]
        points = defaultdict(list)
        for r in data:
            points[int(r['head']),int(r['layer'])].append(
                float(r['bidirectional_transfer'])*np.sign(float(r['total_flip'])))
        if points:
            max_layer = 27 if m=='qwen06' else 23
            h = np.full((max(i for i,j in points)+1,max_layer+1),np.nan)
            for coord, values in points.items():
                h[coord] = np.mean(values)
            top = max(.15, float(np.nanmax(np.abs(h))))
            color = plt.get_cmap('RdBu_r').copy()
            color.set_bad('#f0f0f0')
            image = a.imshow(h, origin='lower',aspect='auto',cmap=color,norm=TwoSlopeNorm(0,-top,top))
            cb = fig.colorbar(image, ax=a, shrink=.85, pad=.02)
            cb.set_label('Aligned transfer (nat)')
        a.set(xlabel='Layer index  •  gray = non-softmax attention',ylabel='Query-head index')
        a.set_title(NAMES[m]+'  |  individual head patch',loc='left',fontweight='bold')
        low, high = [], []
        this = [r for r in specs if r['model']==m and r['metric']=='spectral_minus_random']
        for group,color,offset in [('QK',TEAL,-.13),('OV',PLUM,.13)]:
            members = {(int(r['cut']),r['spec']):r for r in this if r['operator']==group}
            for i,(cut,part) in enumerate((x,y) for x in (10,20,30) for y in ('top','rest')):
                if (cut,part) in members:
                    v,lo,hi = triplet(members[cut,part],100)
                    low.append(lo); high.append(hi)
                    ci_point(b,v,float(i)+offset,lo,hi,horizontal=True,color=color,
                             marker='o' if group=='QK' else 's')
        b.axvline(0,color=GRAY,lw=.8,zorder=0)
        b.set(yticks=cut_positions,yticklabels=labels,xlabel='Spectral minus matched random recovery (pp)')
        b.invert_yaxis()
        b.set_title('Spectral patches in held-out core heads',loc='left',fontweight='bold')
        b.legend(handles=[Line2D([0],[0],marker='o',ls='',color=TEAL,label='QK'),
                          Line2D([0],[0],marker='s',ls='',color=PLUM,label='OV')],
                 frameon=False,loc='best')
        if not this:
            b.text(.5,.5,'Spectral measurements unavailable',transform=b.transAxes,ha='center')
    fig.suptitle('Causal transfer by head and sensitivity to singular directions',fontsize=13,fontweight='bold')
    save(fig,'fig2_head_patching_and_svd_split')


def rescue_h2():
    rs = csv_rows('rescue_paired.csv')
    h2 = csv_rows('openthoughts_h2.csv')
    fig, (a,b) = plt.subplots(1,2,figsize=(10.8,4.4),width_ratios=(.92,1.25),layout='constrained')
    a.axhline(0,color=GRAY,lw=.8)
    a.set_title('Frozen circuit gain',loc='left',fontweight='bold')
    any_rescue = False
    for j,m in enumerate(BASE):
        data = sorted([r for r in rs if r['model']==m and r['group']=='all' and r['metric']=='core_minus_random_delta_gain'],
                      key=lambda r:float(r['scale']))
        for i,r in enumerate(data):
            any_rescue = True
            v,lo,hi = triplet(r)
            ci_point(a,i+(.12 if j else -.12),v,lo,hi,color=(TEAL,PLUM)[j],
                     marker=('o','s')[j],label=NAMES[m] if i==0 else None)
            a.annotate(f'{r["flips"]}/{r["n"]} vs {r["random_flips"]}/{r["n"]}',
                       (i+(.12 if j else -.12),hi if hi is not None else v),
                       textcoords='offset points',xytext=(0,8+8*j),ha='center',fontsize=6.8,color=(TEAL,PLUM)[j])
    if any_rescue:
        a.set(xticks=[0,1,2],xticklabels=['1.25×','1.50×','2.00×'],xlabel='Gain factor',
              ylabel='Selected minus random Δ log-odds gain (nat)')
        a.legend(loc='best',fontsize=8,frameon=False)
        a.margins(x=.20,y=.23)
    else:
        a.text(.5,.51,'Rescue branch did not qualify',transform=a.transAxes,ha='center')
        a.set(xticks=[],yticks=[])
    b.set_title('Natural trace  |  held-out reuse and novelty',loc='left',fontweight='bold')
    points = [('state_reuse',''),('edge_reuse',''),('path_novelty','2'),('path_novelty','3')]
    for j,m in enumerate(BASE):
        data = [r for r in h2 if r['model']==m and r['condition']=='minus_top_16' and r['domain']=='all']
        by_key = {(r['metric'],r.get('hops','')):r for r in data if r['mean']}
        for i,(key,hops) in enumerate(points):
            if (key,hops) not in by_key:
                continue
            r = by_key[key,hops]
            est,lo,hi = triplet(r,100)
            x = i+(-.19,.19)[j]
            ci_point(b,x,est,lo,hi,color=(TEAL,PLUM)[j],marker='o',
                     label=NAMES[m] if i==0 else None)
            if ('shuffle_novelty',hops) in by_key:
                v,l,u = triplet(by_key['shuffle_novelty',hops],100)
                ci_point(b,x+.08,v,l,u,color=(TEAL,PLUM)[j],marker='x')
    b.set(xticks=list(range(4)),xticklabels=['1 node\nreuse','1 edge\nreuse','2-hop\nnovelty','3-hop\nnovelty'],
          ylabel='Held-out rate (%)',ylim=(-2,117))
    if sum(r['metric']=='path_novelty' and r.get('hops')=='3' and r['domain']=='all'
           and r['condition']=='minus_top_16' and r['n']=='2' for r in h2)==2:
        b.text(3,87,'2 paths/model',ha='center',color=GRAY,fontsize=8)
    handles, labels = b.get_legend_handles_labels()
    if handles:
        handles.append(Line2D([0],[0],marker='x',ls='',color=INK))
        b.legend(handles,[*labels,'Frequency / distance shuffle'],frameon=False,fontsize=8,
                 loc='upper center',bbox_to_anchor=(.55,1.01),ncol=2)
    if not h2:
        b.text(.5,.5,'Natural H2 measurements unavailable',transform=b.transAxes,ha='center')
    fig.suptitle('Answer rescue and natural-chain composition are separate tests',fontsize=13,fontweight='bold')
    save(fig,'fig3_intervention_rescue_and_ot_h2')


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,
                         'pdf.fonttype':42,'savefig.dpi':300})
    premise()
    heads()
    rescue_h2()

if __name__=='__main__':
    main()
