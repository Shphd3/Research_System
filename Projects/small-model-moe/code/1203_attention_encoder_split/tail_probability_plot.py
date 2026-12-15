"""Plot a tractable loss surface alongside the observed E06 endpoint decomposition."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


repo = Path(__file__).resolve().parents[4]
data = Path('/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/conflict_train/tail_probability.csv')
out = repo / 'research/small-model-moe/main/explore/1203_attention_encoder_split/tail_probability_landscape.png'
font_manager.fontManager.addfont(repo/'daily_research_reports/backup/2026/09/0921/report_assets/fonts/NotoSansCJKsc-Regular.otf')
plt.rcParams.update({'font.family': 'Noto Sans CJK SC', 'axes.unicode_minus': False})
navy, green, orange = '#233c51', '#007d68', '#aa5415'
fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 4.9), layout='constrained')

def bernoulli_cross_entropy(true, predicted):
    return -true*np.log(predicted) - (1-true)*np.log1p(-predicted)

# Three possible answers. Real probabilities are .90, .08, .02.
mass, identity = np.meshgrid(np.linspace(.025,.34,240), np.linspace(.23,.97,240))
risk = bernoulli_cross_entropy(.10,mass) + .10*bernoulli_cross_entropy(.80,identity)
optimum = bernoulli_cross_entropy(.10,.10) + .10*bernoulli_cross_entropy(.80,.80)
cs = left.contour(mass,identity,risk-optimum, levels=[.005,.015,.035,.07,.12,.18],
                  colors=['#376578'], linewidths=1)
left.clabel(cs,fmt='%.3f',fontsize=8)
left.plot(.10,.80,marker='o',color=navy,ms=7)
left.annotate('总体最优',(.10,.80),xytext=(.038,.87),fontsize=10,color=navy)
left.annotate('',(.245,.80),(.104,.80),arrowprops=dict(arrowstyle='-|>',lw=2.3,color=orange))
left.text(.151,.82,'给所有尾词更多概率',color=orange,fontsize=9.5)
left.set(xlim=(.025,.34),ylim=(.23,.97),xlabel='预测下一词属于尾部的概率',ylabel='已知答案在尾部时，预测为 A 的概率')
left.set_title('示例  ·  总体预测损失的等高线',loc='left',color=navy)
left.text(.030,.246,'线上的数值为相对最优点增加的总体 NLL',color=navy,fontsize=9)

with data.open() as f:
    rows = {(int(r['seed']),r['arm']): r for r in csv.DictReader(f)}
def difference(seed, key):
    return float(rows[seed,'projected'][key])-float(rows[seed,'adamw'][key])
seeds = [17,29,43]
x = np.arange(len(seeds))
for shift,key,label,color in [(-.18,'tail_group_nll','给尾部集合分配概率',orange),
                              (.18,'conditional_nll','在尾部集合内挑对词',green)]:
    vals = [difference(s,key) for s in seeds]
    right.bar(x+shift, vals, .32, color=color,label=label)
    for i,v in enumerate(vals):
        right.text(i+shift,v+(.0009 if v>0 else -.001),f'{v:+.4f}',ha='center',
                   va='bottom' if v>0 else 'top',fontsize=9,color=color)
right.axhline(0,lw=.9,color=navy)
right.set(xticks=x,xticklabels=[f'种子 {s}' for s in seeds],ylim=(-.021,.058),
          ylabel='投影续训减普通续训的 NLL（nat / 尾词）')
right.set_title('真实 DCLM  ·  同一批 14,139 个尾部目标',loc='left',color=navy)
right.legend(frameon=False,loc='upper left',fontsize=9)
for ax in (left,right):
    ax.spines[['top','right']].set_visible(False)
fig.savefig(out,dpi=155,bbox_inches='tight')
