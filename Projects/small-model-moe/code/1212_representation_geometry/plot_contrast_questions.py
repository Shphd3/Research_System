"""Visualize the strict paired comparisons without rerunning a language model."""
import argparse
import csv
from pathlib import Path
from plot import plt,blue,orange,ink,grid,muted

def draw(out, svg):
    with (out/'summary.csv').open() as f:
        rows={(r['swap'],r['style'],r['measure']):r for r in csv.DictReader(f) if r['panel']=='all'}
    fig=plt.figure(figsize=(12.9,4.8))
    fig.text(.04,.90,'改问用途后，模型更容易混淆同一个人的两件物品',size=18,color=ink,weight='bold')
    fig.text(.04,.82,'相同前文，两问都要把各自正确的候选排在前面。每行 1,024 对问题，来自 128 个故事。',size=12,color=muted)
    for j,(key,lab) in enumerate([('two_positions','L19 第 4 号头  ·  只比两处证据'),('two_colors','模型输出  ·  只比两种颜色')]):
        ax=fig.add_axes([.225+.388*j,.25,.30,.41])
        ax.set_xlim(0,103)
        ax.set_ylim(-.5,3.98)
        ax.set_xticks([0,25,50,75,100])
        ax.set_xlabel('两问都选对的比例（%）',fontsize=11.4)
        ax.grid(axis='x',color=grid,lw=1,zorder=-5)
        ax.set_axisbelow(True)
        ax.set_title(lab,loc='left',fontsize=13.6,pad=10,weight='bold')
        ax.set_yticks([])
        for k,swap in enumerate(['person','item']):
            y=3.43-2.48*k
            if not j:
                ax.text(-.56,(y-.445+.5)/4.48,['只换人','只换物品'][k],transform=ax.transAxes,va='center',ha='left',weight='bold',fontsize=13)
                ax.text(-.56,(y-.445+.5)/4.48-.105,['物品相同','人相同'][k],transform=ax.transAxes,va='center',ha='left',color=muted,fontsize=10)
            for i,(style,c,name) in enumerate([('name',blue,'说物品名'),('use',orange,'说用途')]):
                r=rows[swap,style,key]
                mid,lo,hi=[float(r[t])*100 for t in ['estimate','lo','hi']]
                pos=y-.89*i
                if not j:
                    ax.text(-.036,(pos+.5)/4.48,name,transform=ax.transAxes,va='center',ha='right',fontsize=11.7,color=c)
                ax.barh(pos,mid,height=.49,color=c,alpha=.94)
                ax.errorbar(mid,pos,xerr=[[mid-lo],[hi-mid]],ecolor=ink,capsize=3.6,lw=1.6)
                ax.text(107,pos,f'{mid:.1f}%',ha='left',va='center',fontsize=12.3,weight='bold',color=c)
    fig.text(.04,.058,'按故事配对重抽的 95% 区间用黑线表示。并列计错。这里只比较指定的两个候选，其他位置和词仍参与模型原来的计算。',fontsize=10.6,color=muted)
    fig.savefig(svg,metadata={'Date':None})
    fig.savefig(out/'question_contrasts.png',dpi=300)
    fig.savefig(out/'question_contrasts.pdf',metadata={'CreationDate':None})
    plt.close(fig)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('out',type=Path)
    a.add_argument('svg',type=Path)
    args=a.parse_args()
    draw(args.out,args.svg)
