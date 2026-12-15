"""Worked numbers and concept figures. Read only stored forward outputs."""
from pathlib import Path
import argparse,json
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import numpy as np
import plot
from plot import plt,header,footer,ink,muted,cyan,blue,orange,grid

def blank(title,sub,height=5.6):
    f=plt.figure(figsize=(13.6,height))
    header(f,title,sub)
    ax=f.add_axes([0,0,1,1],xlim=(0,13.6),ylim=(0,height),frameon=False)
    ax.set_axis_off()
    return f,ax
def box(ax,x,y,w,h,face,edge='none'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.018,rounding_size=.08',
                 facecolor=face,linewidth=1.05,edgecolor=edge))
def label(ax,x,y,s,c=ink,size=12,ha='center',bold=False):
    ax.text(x,y,s,fontsize=size,va='center',ha=ha,color=c,weight='bold' if bold else 'normal')
def arrow(ax,x1,y1,x2,y2,c=muted):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,linewidth=1.6,color=c))
def mechanism(scores):
    f,ax=blank('一个注意力头怎样从前文读取内容？',
         '固定原文，问 Alice 的相机在哪。分数来自 L19 的第 4 号查询头。箭头表示计算步骤。',5.65)
    box(ax,.55,1.36,2.05,2.66,'#EAF2F9')
    label(ax,1.575,3.58,'当前词位',blue,13,bold=True)
    label(ax,1.575,3.08,'… in the',ink,14)
    label(ax,1.575,2.53,'第 49 位',muted,11)
    label(ax,1.575,1.85,'生成查询 Q',blue,13)
    arrow(ax,2.65,2.65,3.65,2.65)
    label(ax,3.15,3.1,'与键 K',muted,10.8)
    label(ax,3.15,2.23,'算分',muted,10.8)
    for x,s in zip([4.64,6.09,7.52],['位置与词','分数','读取的值']):
        label(ax,x,4.33,s,muted,11.6)
    for i,(word,num) in enumerate(zip(['6   red','15   blue','24   green','33   yellow','其余 46 处'],list(scores)+[None])):
        y=3.82-.557*i
        face='#D9EFE8' if i==0 else '#EDF2F7' if i<4 else '#F5F5F4'
        box(ax,3.72,y-.226,4.47,.45,face)
        label(ax,4.64,y,word,cyan if not i else ink,11.9)
        label(ax,6.09,y,f'{num:.3f}' if num is not None else '也参与',cyan if not i else ink,12)
        label(ax,7.52,y,['V(6)','V(15)','V(24)','V(33)','各自的 V'][i],ink,12)
    arrow(ax,8.22,2.65,9.4,2.65)
    label(ax,8.82,3.1,'计算权重',muted,10.7)
    label(ax,8.82,2.23,'加权求和',muted,10.7)
    box(ax,9.5,1.36,3.5,2.66,'#E2F3EE')
    label(ax,11.25,3.58,'这个头读到的内容',cyan,13,bold=True)
    label(ax,11.25,3.04,'各处的 V 按权重相加',ink,12)
    arrow(ax,11.25,2.78,11.25,2.33,cyan)
    label(ax,11.25,2.05,'与其他头的结果一起',ink,12)
    label(ax,11.25,1.64,'进入后续计算',ink,12)
    label(ax,.6,.86,f'红色位置的权重是绿色位置的 {np.exp(scores[0]-scores[2]):.2f} 倍。比较的两个位置使用同一个归一化分母。',cyan,13,ha='left',bold=True)
    footer(f,'图中只展开四个颜色。全部 50 个可见位置一起分配权重。这里的分数描述位置之间的匹配，模型最后还要给词表中的词打分。')
    plot.export(f,'how_attention_reads')
def demonstration():
    f,ax=blank('两个向量几乎同向，取平均会丢掉什么？',
                '数学例子   /   假设同一句有两个值向量，只看两个位置。两处的共同部分都是 100，用正负号区分细节。',5.15)
    for x,txt in zip([1.99,5.36,8.54,11.66],['读到的两个 V','问题决定权重','加权后的第二个数','能否区分']):
        label(ax,x,3.87,txt,muted,12)
    for j,(face,c,x,y,result) in enumerate([('#E5F3F0',cyan,'(100, +1)    (100, −1)',(1,-1),'能'),
                                          ('#F0F3F6',muted,'(100,  0)    (100,  0)',(0,0),'不能')]):
        h=3.03-j*1.48
        box(ax,.56,h-.61,12.45,1.22,face)
        label(ax,1.99,h+.26,['保留原值','取均值再填回'][j],c,12.5,bold=True)
        label(ax,1.99,h-.24,x,ink,12)
        for k,(a,b) in enumerate([(.9,.1),(.1,.9)]):
            yy=h+(.255 if not k else -.255)
            val=a*y[0]+b*y[1]
            label(ax,5.36,yy,('问题甲' if not k else '问题乙')+f'   {a:.1f}  /  {b:.1f}',ink,12)
            label(ax,8.54,yy,f'{val:+.1f}' if val else '0',c,14,bold=True)
        arrow(ax,3.33,h,3.99,h,c)
        arrow(ax,6.68,h,7.57,h,c)
        arrow(ax,9.53,h,10.55,h,c)
        label(ax,11.66,h,result,c,15,bold=True)
    footer(f,'原向量的余弦相似度为 9,999 / 10,001，约 0.9998。若预测依赖第二个数的符号，把两处都换成均值会抹去这个区别。')
    plot.export(f,'two_values')
def main(root):
    plot.extra=root/'figures'
    story=np.load(root/'full/fixed_story.npz')
    z=np.load(root/'analysis/plot.npz')
    data=np.load(root/'full/stories.npz')
    scores=data['qk'][0,19,4].astype(float)
    v=story['V'][0].astype(float)
    v/=np.linalg.norm(v,axis=-1,keepdims=True)
    triples=[(12,16),(24,28),(15,19)]
    out=dict(words=z['words'].tolist(),fixed_cka_H_L6_L21=float(z['fixed_cka_H'][6,21]),
             natural_cka_H_L6_L21=float(z['cka_H'][6,21]),qk_scores=scores.tolist(),
             ratio=float(np.exp(scores[0]-scores[2])),distance4=[])
    for (p,q),key in zip(triples,['within','across_sentence','across_line']):
        by_head=(v[13,p]*v[13,q]).sum(-1)
        out['distance4'].append(dict(positions=[p,q],tokens=z['words'][[p,q]].tolist(),
            l13_V_by_head=by_head.tolist(),example=float(by_head.mean()),natural=float(z[key+'_V'][13,0])))
    (root/'analysis/worked_example.json').write_text(json.dumps(out,indent=2))
    mechanism(scores)
    demonstration()

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('root',type=Path)
    args.add_argument('figures',type=Path)
    a=args.parse_args()
    plot.dst=a.figures
    main(a.root)
