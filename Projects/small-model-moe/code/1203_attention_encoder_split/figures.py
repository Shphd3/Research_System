"""Draw the two matched attention placements and the held-out language curves."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'research/small-model-moe/main/explore/1203_attention_encoder_split'
DATA=Path('/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/analysis/curves.csv')
font_manager.fontManager.addfont(ROOT/'daily_research_reports/backup/2026/09/0921/report_assets/fonts/NotoSansCJKsc-Regular.otf')
plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False})
NAVY,BLUE,GREEN,ORANGE,GRAY='#183244','#316787','#107361','#b15f17','#62757d'


def diagram():
    fig,ax=plt.subplots(figsize=(12.8,6.1))
    ax.set(xlim=(0,13),ylim=(0,6.2));ax.axis('off')
    def box(x,y,w,h,title,detail,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05,rounding_size=.08',
                                    ec=color,fc='white',lw=1.5))
        ax.text(x+.1,y+h*.66,title,fontsize=13,color=color,va='center',weight='bold')
        ax.text(x+.1,y+h*.28,detail,fontsize=9.8,color=NAVY,va='center')
    def arrow(p,q):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=12,lw=1.3,color=GRAY))
    ax.text(.10,5.83,'在注意力的哪一侧调用专家？',fontsize=22,color=NAVY,weight='bold')
    ax.text(.10,5.43,'两种设计使用相同前缀、路由规则和参数量，各做一次共有读取和一次专门读取。',fontsize=12,color=GRAY)
    for y,label in [(3.62,'前置分路'),(1.62,'后置分路')]:
        ax.text(.08,y+1.06,label,fontsize=14,color=NAVY,weight='bold')
        box(.12,y,2.2,.8,'前缀状态 h','路由选择一个秩 8 专家',BLUE)
        if label=='前置分路':
            items=[(3.02,2.38,'修正查询 Q','专家增量加到专用 Q',GREEN),
                   (6.07,2.44,'读取 K / V','专用 softmax 可变',BLUE)]
        else:
            items=[(3.02,2.38,'读取 K / V','专用 Q 先做 softmax',BLUE),
                   (6.07,2.44,'修正读出 c','专家增量加到上下文',ORANGE)]
        for x,w,t,d,c in items: box(x,y,w,.8,t,d,c)
        box(9.20,y,3.40,.8,'合并、写回、预测下一词','与共有读取取均值，再经 O 和 FFN',BLUE)
        for a,b in [(2.39,2.96),(5.46,6.01),(8.58,9.13)]: arrow((a,y+.4),(b,y+.4))
    ax.text(.1,.75,'跨层共享 K/V 的变体',fontsize=13,color=GREEN,weight='bold')
    ax.text(.1,.30,'前两层先编码因果前缀，从边界状态生成一次 K/V。后两层各自用 Q 读取同一份缓存，所有分支由下一词损失端到端训练。',fontsize=11,color=NAVY)
    fig.subplots_adjust(.015,.015,.99,.985);fig.savefig(OUT/'attention.png',dpi=155);plt.close(fig)


def curves():
    if not DATA.is_file():
        return
    with DATA.open() as f: rows=list(csv.DictReader(f))
    styles=[('dense_wide','宽稠密',GRAY,'--'),('dense_narrow','窄稠密','#91908a',':'),
            ('post_e4','后置四专家',ORANGE,'-'),('pre_e4','前置四专家',GREEN,'-'),
            ('sharedkv_pre_e4','共享 KV 前置',BLUE,'-.')]
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    fig.suptitle('同一训练词元数上的真实 DCLM 损失（三种子均值）',fontsize=14,color=NAVY)
    for axis,metric,title in zip(axes,['all','tail'],['所有验证词元','训练时出现 1–10 次的词元']):
        for arm,label,color,ls in styles:
            selected=[r for r in rows if r['arm']==arm and int(r['step'])>0]
            if not selected:continue
            steps=sorted({int(r['tokens']) for r in selected})
            vals=[np.mean([float(r[metric]) for r in selected if int(r['tokens'])==n]) for n in steps]
            axis.plot(np.asarray(steps)/1000,vals,label=label,color=color,ls=ls,lw=2)
        axis.set_title(title,loc='left');axis.set_xlabel('已训练的预测目标（千）');axis.set_ylabel('验证 NLL（nat / 词元）')
        axis.grid(axis='y',alpha=.2);axis.spines[['top','right']].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.07,right=.98,top=.8,bottom=.28,wspace=.30)
    fig.savefig(OUT/'ntp_curves.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    diagram();curves()
