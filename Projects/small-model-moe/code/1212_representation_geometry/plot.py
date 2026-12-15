"""Standalone vector figures and high-resolution print copies for the frozen observation."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm,colors,patches,ticker

FONT='/data/250010109/tools/markdown-pdf/fonts/NotoSansCJKsc-Regular.otf'
fm.fontManager.addfont(FONT)
ink='#122F46'
muted='#456274'
grid='#DCE7ED'
cyan='#03786E'
plum='#84529F'
orange='#C75022'
blue='#155793'
seq=colors.LinearSegmentedColormap.from_list('scale',['#F5F8FB','#D0E9EB','#81CFCA','#269C9E','#126387','#112A53'])
mpl.rcParams.update({'font.family':fm.FontProperties(fname=FONT).get_name(),'font.size':11.5,
    'axes.edgecolor':grid,'axes.titlecolor':ink,'axes.labelcolor':muted,'text.color':ink,
    'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'xtick.major.size':3,'ytick.major.size':0,'svg.fonttype':'path',
    'svg.hashsalt':'1212geometry','pdf.fonttype':42,'axes.unicode_minus':True})
ticks=[0,5,10,15,20,25,27]
def header(fig,title,sub):
    h=fig.get_size_inches()[1]
    fig.text(.042,1-.17/h,title,fontsize=19,va='top',weight='bold')
    fig.text(.043,1-.59/h,sub,fontsize=12,va='top',color=muted)
def footer(fig,text):
    fig.text(.043,.15/fig.get_size_inches()[1],text,fontsize=10.8,color=muted,va='bottom')
def export(fig,name):
    fig.savefig(dst/(name+'.svg'),metadata={'Date':None})
    fig.savefig(extra/(name+'.png'),dpi=300)
    fig.savefig(extra/(name+'.pdf'),metadata={'CreationDate':None})
    plt.close(fig)
def panel(ax,title):
    ax.set_title(title,loc='left',fontsize=13.5,pad=9,weight='bold')
def heat(ax,a,ttl,bar=False):
    m=ax.pcolormesh(np.arange(29)-.5,np.arange(29)-.5,a,cmap=seq,vmin=0,vmax=1,edgecolors='face',linewidth=.05)
    ax.set_yticks(ticks)
    ax.set_xticks(ticks)
    ax.invert_yaxis()
    ax.set_aspect('equal')
    ax.set_ylabel('层号',labelpad=3)
    panel(ax,ttl)
    return m
def colorbar(fig,m,where,label):
    ax=fig.add_axes(where)
    cb=fig.colorbar(m,cax=ax)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.outline.set_visible(False)
    cb.ax.set_title(label,fontsize=10.8,pad=11)
    cb.ax.tick_params(labelsize=10.8,pad=5)
def cka(fixed=False):
    n=1 if fixed else 2
    f=plt.figure(figsize=(13.6,5.8 if fixed else 9.65))
    if fixed:
        header(f,'固定原文中，三个空间如何排列同一组词位？',
            'Qwen3-0.6B-Base   /   Alice 和 Emma 的原文与原词问题   /   50 个输入位置中取 42 个纯字母词位')
    else:
        header(f,'相邻层的隐藏状态很像，各层对它的改动差异更大',
            'Qwen3-0.6B-Base   /   384 篇留出文本，每篇 8 个位置   /   横纵轴均为层号，颜色越深，线性 CKA 越高')
    h=f.get_size_inches()[1]
    # Use identical coordinates and limits for all six matrices.
    for j,(t,ttl) in enumerate([('H','H   隐藏状态'),('K','K   旋转后的键'),('V','V   值'),
                 ('dH','ΔH   每层加入的变化'),('Kpre','K   旋转前的键'),('V_unit','V   位置向量调至等长')][:3*n]):
        i,col=divmod(j,3)
        ax=f.add_axes([.078+.292*col,(h-1.39-3.32-i*3.97)/h,3.32/13.6,3.32/h])
        m=heat(ax,z[('fixed_' if fixed else '')+'cka_'+t],ttl)
        ax.tick_params(labelsize=10)
    colorbar(f,m,[.930,.255 if fixed else .31,.014,.43 if fixed else .41],'CKA')
    if fixed:
        footer(f,'横纵轴均为层号。只用一则故事估计，词位数少、上下文相同，深色区域不能直接解释成语义分工。')
    else:
        footer(f,'上下两行共用色标。右下先减去各层均值，再令每个位置的 V 等长并重算 CKA。L14 与 L15 从 0.157 升到 0.804。')
    export(f,'fixed_cka' if fixed else 'cka')

def fixed_story():
    f=plt.figure(figsize=(13.6,6.15))
    header(f,'问 Alice 的相机在哪，哪一种改动会改变答案？',
           '保持问题与词位不变，互换两人存放同类物品的柜子。左图和中图比较各层的 H 与原文相差多少，右图看下一词预测。')
    sel=np.array([36,38,39,40,41,42,44,46,47,48,49])
    a=1000*z['fixed_dist_H'][:,:,sel]
    for j,name in enumerate(['相机换柜   红 ↔ 绿','外套换柜   蓝 ↔ 黄']):
        ax=f.add_axes([.074+.306*j,.245,.267,.53])
        s=ax.pcolormesh(np.arange(len(sel)+1)-.5,np.arange(29)-.5,a[j],cmap=seq,vmin=0,vmax=9,
                        edgecolors='face',linewidth=.05)
        panel(ax,name)
        ax.set_xticks(np.arange(len(sel)),z['words'][sel],rotation=47,ha='right',rotation_mode='anchor')
        ax.set_yticks([0,5,10,15,19,21,24,27])
        ax.tick_params(labelsize=10.5)
        ax.invert_yaxis()
        if j==0: ax.set_ylabel('层号')
        ax.axvline(5.5,color='white',lw=1.5)
        ax.add_patch(patches.Rectangle((9.5,20.5),1,1,fill=False,edgecolor=orange,linewidth=1.6))
    colorbar(f,s,[.662,.265,.012,.47],'距离')
    ax=f.add_axes([.742,.245,.233,.53])
    panel(ax,'红色比绿色高多少分？')
    d=z['fixed_logits'][:,0]-z['fixed_logits'][:,2]
    for i,(x,title,answer) in enumerate(zip(d,['原文','相机换柜','外套换柜','两者都换'],z['fixed_top'])):
        c=cyan if x>0 else orange
        ax.barh(i,x,height=.29,color=c)
        ax.text(-2.40,i-.31,title+'   →   '+answer,va='center',fontsize=11.5)
        ax.text(x+(.07 if x>0 else -.07),i,f'{x:+.3f}',ha='left' if x>0 else 'right',
                va='center',fontsize=10.5,color=c)
    ax.set_xlim(-2.55,2.55)
    ax.set_ylim(3.5,-.63)
    ax.axvline(0,lw=.85,color=muted,zorder=0)
    ax.set_xticks([-2,-1,0,1,2])
    ax.set_yticks([])
    ax.set_xlabel('下一词分数差  (logit)')
    footer(f,'距离为 (1 − 余弦相似度) × 1,000。橙框是输入末词 the 在 L21 的输出。箭头后为全词表的首选词。')
    export(f,'fixed_story')

def line_base(ax,ttl,y):
    panel(ax,ttl)
    ax.grid(axis='y',lw=.85,color=grid)
    ax.set_axisbelow(True)
    ax.set_xticks([0,5,10,15,20,24,27])
    ax.set_xlim(-.35,27.4)
    ax.set_xlabel('层号',labelpad=3)
    ax.set_ylabel(y,labelpad=5)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(6))
    ax.tick_params(labelsize=10.5)
def line(ax,data,color,style,lab,scale=1000,shade=True):
    v,lo,hi=data.T*scale
    if shade:ax.fill_between(range(28),lo,hi,color=color,alpha=.13,linewidth=0)
    ax.plot(range(28),v,color=color,ls=style,lw=2,label=lab)
def boundary():
    f=plt.figure(figsize=(13.6,5.95))
    header(f,'句内优势在中层 V 可见，跨换行的差异更大',
           '384 篇自然文本   /   8,853 组同距对照   /   先在篇内平均，再对篇等权。阴影为逐层 95% 区间。')
    for i,(key,title) in enumerate([('raw','V 的三类位置对'),('sentence','同句 − 同段跨句'),('line','同段跨句 − 跨换行')]):
        ax=f.add_axes([.085+.324*i,.23,.246,.52])
        line_base(ax,title,'平均余弦相似度' if not i else '余弦差 × 1,000')
        if i==0:
            for tag,c,ls,lab in [('within',cyan,'-','同句'),('across_sentence',orange,'--','同段跨句'),('across_line',blue,':','跨换行')]:
                line(ax,z[tag+'_V'],c,ls,lab,scale=1,shade=False)
        else:
            ax.axhline(0,lw=1,color=muted)
            for tag,c,ls,lab in [('V',cyan,'-','V'),('K',orange,'--','K 旋转后'),('Kpre',blue,':','K 旋转前')]:
                line(ax,z[key+'_'+tag],c,ls,lab)
            if i==1:ax.set_ylim(-16,21)
            if i==2:ax.set_ylim(-8,87)
        ax.legend(loc='lower center',bbox_to_anchor=(.5,-.345),ncol=3,handlelength=1.55,
                  columnspacing=.85,handletextpad=.35,fontsize=10.2,frameon=False)
    footer(f,'中图和右图使用不同纵轴。正值表示前一组更像。换行仅作段落代理，差异也可能来自排版或主题变化。')
    export(f,'boundary')

def questions():
    f=plt.figure(figsize=(13.6,5.55))
    header(f,'换掉与问题有关的颜色，答案前的表征变化更大',
        '128 个故事   /   每种问法 2,048 个提示   /   每层在输入末词 the 比较两种交换引起的余弦距离，正值表示更受相关事实影响。')
    for j,(tag,ttl) in enumerate([('H','H   隐藏状态'),('K','K   旋转后的键'),('V','V   值')]):
        ax=f.add_axes([.077+j*.319,.25,.255,.49])
        line_base(ax,ttl,'相关 − 无关  (× 1,000)' if j==0 else '距离差  (× 1,000)')
        ax.axhline(0,color=muted,lw=1)
        for mode,c,ls,lab in [('name',blue,'-','直接说物品名'),('use',orange,'--','描述物品用途')]:
            a=z[f'contrast_{tag}_{mode}_all']
            line(ax,a,c,ls,lab)
            l=a[:,0].argmax()
            ax.plot(l,a[l,0]*1000,'o',color=c,markersize=4.7)
        ymax=max(z[f'contrast_{tag}_name_all'][:,2])*1000
        ax.set_ylim(-ymax*.065,ymax*1.2)
        ax.legend(loc='upper left',fontsize=10.5,frameon=False,handlelength=2.2,borderpad=.25)
    footer(f,'阴影为按故事重抽的逐层 95% 区间。各图纵轴范围不同。圆点标出样本内最高均值。这里读取的是当前词位，不能由此判断历史 KV 能否合并。')
    export(f,'semantic')

def scores():
    f=plt.figure(figsize=(13.6,5.85))
    header(f,'把正确位置排第一，和最终说对颜色相隔多远？',
       '左图和中图只在文中四个颜色位置里比较注意力分数。右图比较答案偏好及全词表表现。每种问法使用相同的 128 个故事。')
    for j,(key,ttl) in enumerate([('name','直接说物品名'),('use','描述物品用途')]):
        ax=f.add_axes([.072+.264*j,.236,.22,.52])
        panel(ax,ttl)
        m=ax.pcolormesh(np.arange(17)-.5,np.arange(29)-.5,z['hit_'+key][:,:,0]*100,
                        cmap=seq,vmin=0,vmax=100,edgecolors='face',linewidth=.05)
        ax.invert_yaxis()
        ax.set_xlabel('查询头编号')
        ax.set_xticks([0,2,4,6,8,10,12,15])
        ax.set_yticks([0,5,10,15,19,23,27])
        if not j:ax.set_ylabel('层号')
        ax.add_patch(patches.Rectangle((3.5,18.5),1,1,fill=False,edgecolor='#EA6327',linewidth=1.8))
    colorbar(f,m,[.574,.25,.012,.46],'命中 %')
    ax=f.add_axes([.705,.236,.246,.52])
    panel(ax,'原词与用途问法')
    for j,(key,c,style,lab) in enumerate([('name',blue,'o','原词'),('use',orange,'s','用途')]):
        src=np.genfromtxt(srcdir/'answers.csv',delimiter=',',names=True,encoding='utf-8',dtype=None)
        a=src[src['style']==key]
        y=[z['hit_'+key][19,4]]
        for k in ['pair','four','open','open_pair']:
            item=a[a['metric']==k][0]
            y.append([item['rate'],item['lo95'],item['hi95']])
        x,l,h=np.array(y).T*100
        ax.errorbar(x,np.arange(len(y))+.11*(j*2-1),xerr=[x-l,h-x],fmt=style,color=c,capsize=2.5,label=lab)
    ax.set_yticks(range(5),['定位','两色成对','四色单题','开放单题','开放成对'])
    ax.set_ylim(4.62,-.6)
    ax.set_xlim(39,101)
    ax.grid(axis='x',color=grid)
    ax.set_xlabel('命中率  (%)')
    ax.legend(loc='upper left',frameon=False,fontsize=10.5,ncol=2,handletextpad=.25,columnspacing=.65)
    footer(f,'橙框和“定位”对应 L19 第 4 号查询头。单题和定位各 2,048 次，成对各 1,024 对，两版均对才计入。误差棒为按故事重抽的 95% 区间。')
    export(f,'reading')

def facts():
    import json
    d=json.loads((srcdir/'paired_read.json').read_text())
    f=plt.figure(figsize=(13.6,5.6))
    header(f,'同一段话换四个问题，模型把哪条事实排在前面？',
        '固定故事   /   L19 第 4 号查询头   /   行是问题，列是文中颜色词。格内为该头从末词 the 指向颜色位置的分数。')
    for j,(key,title,labels) in enumerate([('name','直接问物品名',['Alice · 相机','Alice · 外套','Emma · 相机','Emma · 外套']),
            ('use','改问物品的用途',['Alice · 拍照','Alice · 保暖','Emma · 拍照','Emma · 保暖'])]):
        ax=f.add_axes([.148+.457*j,.285,.313,.47])
        panel(ax,title)
        rows=list(d[key]['example_qk'].values())
        a=np.array([row['scores'] for row in rows])
        m=ax.pcolormesh(np.arange(5),np.arange(5),a,cmap=seq,vmin=6,vmax=11.5,edgecolors='white',linewidth=1.3)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(4)+.5,['红','蓝','绿','黄'])
        ax.set_yticks(np.arange(4)+.5,labels)
        ax.tick_params(length=0,pad=6)
        for i in range(4):
            for k in range(4):
                ax.text(k+.5,i+.5,f'{a[i,k]:.2f}',ha='center',va='center',fontsize=12.2,
                        color='white' if a[i,k]>=9.15 else ink)
            k=int(a[i].argmax())
            ax.add_patch(patches.Rectangle((k+.018,i+.025),.964,.95,edgecolor=orange,linewidth=2.4,fill=False))
    footer(f,'橙框标出每行最高分。正确位置在对角线上。问 Emma 用来拍照的物品时，这个头把黄色排在绿色之前，模型最后仍选了绿色。')
    f.text(.043,.105,'两种提问下，模型全词表首选都依次为红、蓝、绿、黄。分数是缩放后的 Q 和 K 的内积，未做 softmax。',fontsize=11.1,color=ink)
    export(f,'fixed_reading')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('figures',type=Path)
    a=p.parse_args()
    srcdir=a.root/'analysis'
    z=np.load(srcdir/'plot.npz')
    dst=a.figures
    extra=a.root/'figures'
    for folder in (dst,extra):folder.mkdir(exist_ok=True)
    fixed_story()
    cka()
    cka(True)
    boundary()
    questions()
    scores()
    facts()
