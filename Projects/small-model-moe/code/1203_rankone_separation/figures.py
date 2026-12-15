"""Render the algorithm handoff and synthetic sample/time comparison."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT/'research/small-model-moe/main/explore/1203_rankone_separation'
RAW = Path('/data/250010109/MoE_Router/experiments/1203_rankone_separation')
FONT = ROOT/'daily_research_reports/backup/2026/09/0921/report_assets/fonts/NotoSansCJKsc-Regular.otf'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FONT).get_name(),
                     'axes.unicode_minus':False,'savefig.facecolor':'white'})
NAVY, GREEN, BLUE, GREY, AMBER = '#102d40','#087564','#276298','#62737b','#a65812'


def architecture():
    fig, a = plt.subplots(figsize=(13, 6.25))
    a.set(xlim=(0, 13), ylim=(0, 6.25)); a.axis('off')
    def box(x,y,w,h,title,body,color):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07,rounding_size=0.09',
                                  ec=color,fc='white',lw=1.5))
        a.text(x+.16,y+h*.65,title,color=color,fontsize=13,weight='bold',va='center')
        a.text(x+.16,y+h*.30,body,color=NAVY,fontsize=10,va='center')
    def arrow(p,q):
        a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=12,color=GREY,lw=1.3))
    a.text(.12,5.94,'从同一条样本中分别学习共有信息和长尾细节',color=NAVY,fontsize=22,weight='bold')
    a.text(.13,5.54,'实际联合实验  ·  36 维旋转输入  ·  理想簇号可见  ·  未命中专门簇也保留完整预测',color=GREY,fontsize=12)
    box(.16,2.58,2.74,1.18,'输入 x 与当前簇号','先用 8 批训练稠密 W',BLUE)
    box(4.55,4.34,3.85,.76,'共有 rank-one','每条样本都走，系数继续学习',GREEN)
    box(4.55,3.12,3.85,.76,'共有空间的剩余 3 维','每条样本都走，汇集跨簇样本',GREEN)
    box(4.55,1.90,3.85,.76,'8 个可选专门簇，各 4 维','有匹配才调用该簇的专家',AMBER)
    box(4.55,.68,3.85,.76,'所有未解释的输入分量','经过可训练的全宽残余通路',GREY)
    box(10.08,2.58,2.57,1.18,'四路输出求和','同一个目标与平方误差',BLUE)
    for yy in [4.72,3.50,2.28,1.06]:
        arrow((2.99,3.17),(4.45,yy)); arrow((8.49,yy),(9.97,3.17))
    a.text(.16,.12,'切换时沿各子空间分解当前 W，预测守恒。切换后，用已经见过的样本估计各路步长，统一按全局批量求梯度。',fontsize=11,color=NAVY)
    fig.subplots_adjust(.015,.018,.995,.985)
    fig.savefig(OUT/'architecture.png',dpi=155);plt.close(fig)


def comparison():
    import csv
    with (RAW/'joint/covariance/timing.csv').open() as f:
        records = [r for r in csv.DictReader(f) if int(r['seed'])>=1400]
    arms = ['adam','estimated','covariance']
    labels = ['稠密 Adam','分支 + 分块步长','稠密协方差预条件']
    colors = [GREY,GREEN,BLUE]
    fig,axs=plt.subplots(1,2,figsize=(10.2,3.6))
    for metric,ax,title in zip(['steps','seconds'],axs,['首次达标所需训练样本','首次达标所需单线程 CPU 时间（ms）']):
        for i,(arm,c) in enumerate(zip(arms,colors)):
            vals=[np.median([float(r[metric]) for r in records if int(r['seed'])==seed and r['arm']==arm])
                  * (128 if metric=='steps' else 1000) for seed in range(1400,1406)]
            med=np.median(vals)
            ax.barh(i,med,color=c,height=.55)
            ax.plot([min(vals),max(vals)],[i,i],color=NAVY,lw=1.4,marker='|',markersize=7)
            ax.text(max(vals)+(.03*(4250 if metric=='steps' else 6)),i,
                    f'{med:,.0f}' if metric=='steps' else f'{med:.2f}',va='center',fontsize=10)
        ax.set_yticks(range(3),labels);ax.invert_yaxis();ax.set_title(title,loc='left',fontsize=12)
        ax.spines[['right','top','bottom']].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.set_xlim(0,5300 if metric=='steps' else 8)
    fig.subplots_adjust(left=.14,right=.99,top=.82,bottom=.17,wspace=.60)
    fig.text(.01,.02,'六个新增种子。柱为中位数，横线为范围。三项预测误差均需降至初始值的 5%。',color=GREY,fontsize=9)
    fig.savefig(OUT/'efficiency.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    architecture();comparison()
