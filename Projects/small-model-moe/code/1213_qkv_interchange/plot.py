"""E02 figures. Plot only source CSVs and the prespecified bootstrap result."""
import csv,json,sys
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm, colors, patches
import numpy as np

root=Path(sys.argv[1])
svg=Path(sys.argv[2])
bins=root/'figures'
for path in [bins,svg]:path.mkdir(parents=True,exist_ok=True)
font='/data/250010109/tools/markdown-pdf/fonts/NotoSansCJKsc-Regular.otf'
fm.fontManager.addfont(font)
ink='#142E44'; teal='#067466'; orange='#BF501E'; grey='#627789'; blue='#19538B';grid='#D7E1E9'
mpl.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':12.5,
 'text.color':ink,'axes.titlecolor':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':ink,
 'axes.edgecolor':grid,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'ytick.major.size':0,'xtick.major.size':3,'svg.fonttype':'path','svg.hashsalt':'e02',
 'pdf.fonttype':42,'axes.unicode_minus':True})
def read(which):
    with (root/'results'/(which+'.csv')).open() as fp:return list(csv.DictReader(fp))
effects={(int(x['L']),x['arm']):x for x in read('effects') if x['role']=='item'}
contrasts={(int(x['L']),x['contrast']):x for x in read('contrasts') if x['role']=='item'}
s=json.loads((root/'results/summary.json').read_text())
def ci(row):
    return [float(row[k]) for k in ['mean','lo','hi']]
def save(fig,name):
    fig.savefig(bins/(name+'.pdf'))
    fig.savefig(bins/(name+'.png'),dpi=300)
    fig.savefig(svg/(name+'.svg'))
    fig.savefig(bins/(name+'_view.png'),dpi=102)
    plt.close(fig)
def title(fig,t,cap):
    fig.text(.035,.948,t,fontsize=18.5,weight='bold',va='center')
    fig.text(.035,.872,cap,fontsize=11.8,va='center',color=grey)
def point(ax,y,v,col,digits=3,off=.018):
    m,lo,hi=v
    ax.plot([lo,hi],[y,y],color=col,lw=2.8,solid_capstyle='round')
    ax.scatter([m],[y],s=59,facecolor=col,edgecolor='white',linewidth=.7,zorder=4)
    ax.text(hi+off,y,f'{m:.{digits}f}',color=col,ha='left',va='center',fontsize=12)
def init(ax,labels,xlim,xt):
    ax.set_yticks(list(range(len(labels))),labels)
    ax.set_ylim(len(labels)-.48,-.55)
    ax.set_xlim(xlim);ax.set_xticks(xt)
    ax.grid(axis='x',color=grid,lw=.8);ax.set_axisbelow(True)
    ax.axvline(0,c=grey,lw=.9)
def first():
    f=plt.figure(figsize=(12,5.6))
    title(f,'同样能选对位置，改变答案的幅度却相差很大','L19   /   同一人换物品   /   128 个故事，512 个有向问题   /   正值表示偏向另一件物品的柜色')
    a=f.add_axes([.16,.225,.31,.458]); b=f.add_axes([.65,.225,.31,.458])
    a.set_title('只改两处权重的比例',loc='left',fontsize=14,pad=12)
    init(a,['第 4 号头','另一人的位置','同幅改第 5 号头'],(-.004,.12),[0,.03,.06,.09,.12])
    for y,op in enumerate(['P04','U04','twin']):
        point(a,y,ci(effects[19,op]),[teal,grey,grey][y],digits=4,off=.004)
    b.set_title('逐步扩大替换范围',loc='left',fontsize=14,pad=12)
    init(b,['第 4 号头比例','第 5 号头比例','16 个头的比例','16 个头的 Q'],(-.024,.726),[0,.2,.4,.6])
    for y,op in enumerate(['P04','P05','Pall','Q']):
        point(b,y,ci(effects[19,op]),[teal,orange,blue,blue][y],off=.021)
    for ax in (a,b):ax.set_xlabel('两色分差平均减少量（logit）',fontsize=12)
    f.text(.035,.035,'线段为按故事重抽的逐项 95% 区间。两图横轴刻度不同。左图第三行把第 4 号头的改变量送给第 5 号头，右图第二行用第 5 号头自己的比例。',fontsize=10.4,color=grey)
    save(f,'choice')
def second():
    f=plt.figure(figsize=(12,5.2))
    title(f,'改变物品名，K 的作用更大。改变柜色，V 的作用更大。','L19   /   在答前位置只替换两个颜色位置的历史向量，减去改动另一人两条记录的效果')
    for ix,(kind,txt) in enumerate([('name','物品交换 · 红蓝位置不动'),('color','柜色交换 · 物品位置不动')]):
        ax=f.add_axes([.107+.49*ix,.225,.36,.455])
        ax.set_title(txt,loc='left',pad=12,fontsize=14)
        init(ax,['仅 K','仅 V','一起换'],(-.027,.73),[0,.2,.4,.6])
        for y,op in enumerate(['K','V','KV']):
            point(ax,y,ci(contrasts[19,kind+'_'+op+'_net']),[blue,orange,grey][y],off=.024)
        ax.set_xlabel('两色分差的净减少量（logit）',fontsize=12)
    f.text(.035,.035,'两图使用同一尺度。点表示全部 512 个方向的均值，线段为 128 个故事重抽的逐项 95% 区间。正值越大，最终输出越偏向改写后的答案。',fontsize=10.7,color=grey)
    save(f,'kv')
def layers():
    f=plt.figure(figsize=(12,8.2))
    f.text(.035,.952,'同一次问题交换，在 L19 和 L22 对答案产生相反影响',fontsize=18.5,weight='bold')
    f.text(.035,.9,'同一人换物品   /   横轴均为层号   /   正值向另一版答案移动，负值让原正确颜色相对更占优',color=grey)
    a=f.add_axes([.11,.566,.85,.253])
    a.axhline(0,c=grey,lw=.8)
    for l in (19,22):a.axvspan(l-.48,l+.48,color='#E0EAF3',alpha=.78)
    for op,c,name in [('Q',blue,'替换全层 Q'),('Pall',orange,'只换全层两色比例')]:
        y,lo,hi=np.array([ci(effects[l,op]) for l in range(28)]).T
        a.fill_between(np.arange(28),lo,hi,color=c,alpha=.18,lw=0)
        a.plot(y,color=c,label=name,lw=2,marker='o',markersize=4.5 if op=='Q' else 3.2)
    a.legend(loc='lower left',frameon=False,fontsize=11.5)
    a.set_xlim(-.5,27.5);a.set_ylim(-1.05,.82)
    a.set_xticks([0,4,8,12,16,19,22,25,27]);a.set_ylabel('分差减少量（logit）',fontsize=11.8)
    a.text(18,.61,'L19   +0.560',color=blue,ha='right',fontsize=12)
    a.text(21.3,-.87,'L22   −0.821',color=blue,ha='right',fontsize=12)
    a.grid(axis='y',color=grid,alpha=.6)
    b=f.add_axes([.11,.178,.85,.293])
    m=np.array([[float(effects[l,f'P{h:02}']['mean']) for l in range(28)] for h in range(16)])
    cmap=colors.LinearSegmentedColormap.from_list('signed',['#912D13','#E69252','#FFF8F3','#F4F8FB','#65ADBA','#0C446F'],N=512)
    norm=colors.SymLogNorm(linthresh=.025,vmin=-.9,vmax=.9,base=10)
    im=b.imshow(m,aspect='auto',interpolation='nearest',cmap=cmap,norm=norm)
    b.set_title('逐头只换两色比例，每格一次独立干预',loc='left',pad=9,fontsize=13)
    b.set_yticks([0,2,4,5,7,9,11,13,15]);b.tick_params(axis='y',labelsize=9.9)
    b.set_xticks(range(28));b.tick_params(axis='x',labelsize=10.5)
    b.set_ylabel('查询头编号')
    for l,h in [(19,4),(19,5),(22,7),(22,9)]:
        b.add_patch(patches.Rectangle((l-.49,h-.48),.98,.96,fill=False,edgecolor=ink,linewidth=1))
    ca=f.add_axes([.19,.089,.66,.018]);cb=f.colorbar(im,cax=ca,orientation='horizontal')
    cb.set_ticks([-.8,-.2,-.05,0,.05,.2,.8],labels=['−0.8','−0.2','−0.05','0','+0.05','+0.2','+0.8'])
    cb.ax.tick_params(labelsize=10.5)
    f.text(.035,.016,'上图阴影为逐层 95% 区间。下图颜色采用对称对数刻度，零附近为线性。方框标出文中讨论的头。全图来自同一批 128 个故事。',fontsize=10.7,color=grey)
    save(f,'layers')
def behavior():
    f=plt.figure(figsize=(12,5.3))
    title(f,'两问都要答对时，临时规则最难','同一对题中，正确颜色必须随提问或规则翻转。左图只比较两个历史位置，右图只比较两个颜色的输出分数。')
    panels=['person','item','use','rule']
    for j,(key,name) in enumerate([('head_ci','L19 第 4 号头选对位置'),('paired_ci','模型更偏好正确颜色')]):
        a=f.add_axes([.123+.49*j,.232,.336,.445])
        init(a,['换人','换物品','换用途','换规则'],(-.04,1.24),[0,.25,.5,.75,1])
        a.set_xticklabels(['0','25','50','75','100'])
        a.set_title(name,loc='left',fontsize=14,pad=12)
        for y,role in enumerate(panels):
            v=s['panels'][role]
            m,lo,hi=v[key]
            color=teal if y<2 else (blue if y==2 else orange)
            a.plot([lo,hi],[y,y],color=color,lw=2.6)
            a.scatter(m,y,color=color,s=55,edgecolor='white',lw=.6,zorder=5)
            a.text(hi+.04,y,f'{100*m:.1f}%',va='center',fontsize=11.6,color=color)
        a.set_xlabel('两次都排对的题对比例（%）',fontsize=12)
    f.text(.035,.037,'换人、换物品和换规则各 256 对，换用途 128 对。线段为按故事重抽的逐项 95% 区间。计算时未限制模型可读取的位置或可输出的词。',color=grey,fontsize=10.7)
    save(f,'behavior')
first();second();layers();behavior()
