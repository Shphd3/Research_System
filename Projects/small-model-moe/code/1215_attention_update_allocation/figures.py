"""Generate editable standalone vector charts from final paired readouts. No transformations of image assets."""
import math,html,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from register import REPO,ROOT
BASE=REPO/'daily_research_reports/1215/attention'
FIG=BASE/'figures'
TABLES=BASE/'tables'
for p in [BASE,FIG,TABLES]:p.mkdir(exist_ok=True,parents=True)
def frame(group,name):return pd.read_csv(ROOT/group/(name+'.csv'))
def real(name):return frame('real_results',name)
def review(name):return frame('reviews',name)
INK='#152f40';MUT='#4f6270';TEAL='#007465';ORANGE='#bb4724';BLUE='#315eb0';ALT='#977228';FAINT='#d6e0e6';WHITE='#ffffff';BG='#f2f6f6';VIOLET='#79539a'
FONT="Noto Sans CJK SC, Noto Sans SC, PingFang SC, Microsoft YaHei, sans-serif"
def esc(t):return html.escape(str(t),quote=True)
class Art:
    def __init__(self,w,h,title,desc,superhead=''):
        self.w=w;self.h=h
        self.data=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" style="font-family:{FONT};font-variant-numeric:tabular-nums"><title>{esc(title)}</title><desc>{esc(desc)}</desc>']
        self.box(0,0,w,h,WHITE)
        if superhead:self.text(39,35,superhead,16,TEAL,700)
    def box(self,x,y,w,h,fill,rx=0,border='none'):
        self.data.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="{rx}" fill="{fill}" stroke="{border}"/>')
    def text(self,x,y,t,s=18,c=INK,bold=400,side='start'):
        self.data.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{s}" font-weight="{bold}" fill="{c}" text-anchor="{side}">{esc(t)}</text>')
    def line(self,x,y,X,Y,c=FAINT,w=1,dash=''):
        self.data.append(f'<line x1="{x:.2f}" x2="{X:.2f}" y1="{y:.2f}" y2="{Y:.2f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    def dot(self,x,y,r,c,stroke=WHITE):
        self.data.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" fill="{c}" stroke="{stroke}" stroke-width="1.5"/>')
    def curve(self,points,c,w=4,dash=''):
        coords=' '.join(f'{a:.2f},{b:.2f}' for a,b in points)
        self.data.append(f'<polyline points="{coords}" fill="none" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}" stroke-linecap="round" stroke-linejoin="round"/>')
    def save(self,fn):
        p=FIG/(fn+'.svg')
        p.write_text('\n'.join(self.data+['</svg>'])+'\n')
        return p
def pathplot(a,x,y,w,h,xs,ys,Ytick,yformat,xticks,xf,lines,tint=None):
    X=lambda t:x+w*(t-xs[0])/(xs[1]-xs[0])
    Y=lambda t:y+h-h*(t-ys[0])/(ys[1]-ys[0])
    if tint is not None:
        a.box(X(tint),y,X(xs[1])-X(tint),h,'#fff3ea')
        a.line(X(tint),y,X(tint),y+h,ORANGE,1.4,'4 4')
    for v in Ytick:
        a.line(x,Y(v),x+w,Y(v),FAINT,1.25)
        a.text(x-12,Y(v)+6,yformat(v),16,MUT,400,'end')
    for t in xticks:
        a.line(X(t),y+h,X(t),y+h+5,MUT,1)
        a.text(X(t),y+h+27,xf(t),16,MUT,400,'middle')
    for xx,yy,c,d in lines:
        points=list(zip(map(X,xx),map(Y,yy)))
        a.curve(points,c,3.5,d)
        for i,(sx,sy) in enumerate(points):
            if len(points)<=16 or i==len(points)-1:a.dot(sx,sy,5,c)
    return X,Y
def story():
    a=Art(1080,488,'读到 Jim 的注意力没有变，输出 Jim 的概率却上升了','同一篇问答，V 投影更新后，首词元的概率上升。右侧用同样的常规训练，比较写过和没有写过的结果。','01   /   真实问题 · Qwen3-0.6B-Base · 第 19 层，零基')
    a.text(38,78,'《Time Piece》的编剧是谁？',30,INK,700)
    a.text(39,114,'材料一给出 Jim Henson。材料二讲《Alarm》，给出 Gerard Stembridge。模型先要填下一个词元。',18,MUT)
    x=review('stories')
    ex=x[(x.fact==785571)&x.block.eq('v')&x.rule.eq('dense')&x.panel.eq('reverse')].iloc[0]
    a.text(39,167,'只更新 V',22,INK,700)
    a.text(494,167,'注意力',17,BLUE,600,'end')
    a.text(355,167,'输出 Jim 的概率',17,TEAL,600,'end')
    a.line(39,181,499,181)
    for j,(suffix,label)in enumerate([('base','未写入'),('post','写入一次'),('final','再学四批')]):
        yy=215+59*j
        v=ex['p_'+suffix]
        a.text(39,yy,label,17)
        a.box(145,yy-15,146,16,BG,3)
        a.box(145,yy-15,146*v,16,TEAL,3)
        a.text(361,yy,f'{100*v:.2f}%',17,TEAL,650,'end')
        a.text(496,yy,f"{100*ex['p_evidence_'+suffix]:.2f}%",17,BLUE,650,'end')
    a.line(530,146,530,389)
    a.text(565,167,'同一反序题，跳过首次写入',22,INK,700)
    g=review('sham_items')
    g=g[g.fact.eq(785571)&g.block.eq('v')].pivot(index='step',columns='skip',values='p')
    lines=[(range(6),g[0].values,TEAL,''),(range(6),g[1].values,ORANGE,'7 4')]
    X,Y=pathplot(a,632,195,325,158,(0,5),(.3,.7),[.3,.5,.7],lambda x:f'{x*100:.0f}%',range(6),lambda t:['起点','写入','1','2','3','4'][t],lines)
    for i,c in [(0,TEAL),(1,ORANGE)]:a.text(970,Y(g[i].iloc[-1])+6,f'{100*g[i].iloc[-1]:.1f}%',18,c,700)
    for j,(t,c) in enumerate([('实际写入',TEAL),('跳过写入',ORANGE)]):
        ax=640+184*j
        a.line(ax,406,ax+30,406,c,3,'7 4' if j else '')
        a.text(ax+40,411,t,16,c,600)
    a.text(39,394,'条长以 100% 为满格。注意力取 16 头平均。',16,MUT)
    a.line(39,429,1041,429)
    a.text(39,460,'同题反序读取。右图 1 到 4 为后续常规批次数。只更新一层的 V，共享路径。首词元正确不代表整答正确。',16,MUT)
    a.save('01-jim')
def trace():
    a=Art(1080,484,'答得更好时，最初那次学习的额外作用也会减弱','真实问题的总改善分成两份。常规学习本来就能带来的改善，以及最初写入的额外收益。两者按相同损失计量并且相加等于总改善。','02   /   真实问答 · Qwen3-0.6B-Base · 只更新 L19 V')
    a.text(38,79,'答得更好了。最初那次学习还贡献了多少？',28,INK,700)
    a.text(39,116,'32 题换序重问。每根柱子的总高度，都是相对同一起点减少的首词元损失。',18,MUT)
    x=real('sham');m=x[x.block.eq('v')&x.arm.eq('dense')].sort_values('later_steps')
    assert np.allclose(m.net+m.common_only,m.total_gain)
    Y=lambda n:382-n*530
    for k in [0,.1,.2,.3,.4]:
        a.line(98,Y(k),672,Y(k));a.text(82,Y(k)+6,f'{k:.1f}',17,MUT,400,'end')
    a.text(52,148,'nat',16,MUT)
    for j,row in enumerate(m.itertuples()):
        X=124+j*113
        a.box(X,Y(row.common_only),69,530*row.common_only,'#a9c4e8')
        a.box(X,Y(row.total_gain),69,530*row.net,TEAL)
        a.text(X+34,Y(row.total_gain)-11,f'{row.total_gain:.3f}',16,INK,600,'middle')
        a.text(X+34,Y(row.total_gain)+row.net*265+6,f'{row.net:.3f}',15,WHITE,600,'middle')
        a.text(X+34,409,'刚写入'if j==0 else f'{j} 批后',16,MUT,400,'middle')
    a.box(712,154,323,250,BG,12)
    for j,(name,f,c) in enumerate([('首次写入额外贡献','net',TEAL),('只学常规题的贡献','common_only',BLUE)]):
        top=195+102*j
        a.dot(743,top-6,7,c)
        a.text(762,top,name,19,INK,600)
        a.text(758,top+44,f'{m[f].iloc[0]:.4f}   →   {m[f].iloc[-1]:.4f}',23,c,700)
    a.text(39,460,'两条轨迹只在第一批有别。其余四批各 8 题，顺序完全一致。深绿部分是两条轨迹的损失差。',16,MUT)
    a.save('02-retention')
def boundary():
    a=Art(1080,525,'PC2 的高频差异多大程度来自空白词元','剔除空白词元重算频率差，并比较相同测点下三种投影替换造成的下一个词元损伤。','03   /   冻结表征 · Qwen3.5-2B-Base · L23 的 O 输出')
    a.text(38,78,'PC2 大量响应换行。换成相同词元的均值会怎样？',28,INK,700)
    act=frame('analysis_pc-r1','activation')
    m=act[act.pc.eq(2)].set_index('group')
    z=real('pc_verify')
    ex=z[z.pc.eq(2)&z.group.eq('strong_ws_enough')].iloc[0]
    a.text(39,119,'A   分母是各档内的出现次数',19,INK,650)
    a.text(574,119,'B   同一批 2,796 个强激活空白位置',19,INK,650)
    a.text(39,150,'强激活率，绝对标准分至少 2',16,MUT)
    a.text(574,150,'干预让下词损失增加多少，单位为 nat',16,MUT)
    for x,w,k,h in [(163,270,10,'%'),(747,206,.10,'')]:
        for tick in range(3):
            h0=x+tick*w/2
            a.line(h0,185,h0,396)
            a.text(h0,177,(f'{tick*k/2:g}%'if h else f'{tick*k/2:.2f}'),14,MUT,400,'middle')
    for j,(key,txt,c) in enumerate([('freq1000','高频词',TEAL),('freq1_4','低频词',BLUE),('other_high','高频去空白',TEAL),('other_low','低频去空白',BLUE)]):
        y=219+j*50
        v=m.loc[key,'rate']*100
        a.text(39,y,txt,17)
        a.box(163,y-14,270*v/10,17,c,1)
        a.text(514,y,f'{v:.3f}%',17,c,650,'end')
    a.line(38,292,516,292)
    a.line(545,107,545,405)
    for j,(f,name,c)in enumerate([('drop','全局均值',ORANGE),('random','等幅随机扰动',MUT),('conditional','相同词元均值',TEAL)]):
        y=227+j*71
        val=ex[f]
        a.text(574,y,name,17)
        a.box(747,y-14,206*val/.10,17,c,1)
        a.text(1041,y,f'+{val:.4f}',17,c,650,'end')
    a.line(39,420,1040,420)
    a.text(39,452,'高频和低频由发现集计数定义，分别为至少 1,000 次和 1–4 次。去空白时同时重算分子和分母。',16,MUT)
    a.text(39,484,'B 图在另一份文本估计每个词元的平均投影，至少出现 16 次。随机对照取两条等幅方向的正负平均。',16,MUT)
    a.save('03-pc2')
if __name__=='__main__':
    story();trace();boundary()

def mix():
    w=frame('synthetic_results','syn-r2_curves')
    a=Art(1080,510,'交给专家的那部分，在常规训练里保持得更好吗','比较四种基底的同范数更新。四个独立规则世界里三个变差，一个变好。','04   /   受控英语 NTP · 两层小模型 · O 更新 · 四个独立规则世界')
    a.text(39,78,'例外不再出现后，两种模型都很快遗忘',29,INK,700)
    a.text(39,116,'纵轴为 42 个例外组合的平均答案损失。越低越好。浅橙区域只学习常规句。',18,MUT)
    curves=[]
    for k,color,dash in [('a0',TEAL,''),('equal',ORANGE,'7 5')]:
        q=w[w.run.str.match('o_split_[FEST]_'+k+'_')].groupby('tokens',as_index=False)['tail'].mean()
        curves.append((q.tokens.values/1e3,q['tail'].values,color,dash))
    a.text(39,158,'nat',16,MUT)
    X,Y=pathplot(a,89,166,493,226,(57.344,688.128),(0,7.4),[0,2,4,6],str,[57.344,229.376,401.408,573.44,688.128],lambda x:f'{x:.0f}',curves,573.44)
    for j,(name,col)in enumerate([('共享',TEAL),('等长专家',ORANGE)]):
        px=170+153*j
        a.line(px,149,px+33,149,col,3,'7 4'if j else '')
        a.text(px+43,155,name,16,col,600)
    a.text(329,451,'新增训练词元数，千',16,MUT,400,'middle')
    a.line(628,145,628,449)
    a.text(665,159,'末步差值 · 专家减共享',19,INK,650)
    d=frame('synthetic_results','paired')
    q=d[d.block.eq('o')&d.definition.eq('ALL')&d.rule.eq('equal')].iloc[0]
    ox=800
    a.line(ox,190,ox,400,MUT,1.4)
    for j in range(4):
        n=12151+j
        val=q['seed'+str(n)]
        y=214+50*j
        c=TEAL if val<0 else ORANGE
        a.text(665,y,'世界 '+str(n),16)
        a.box(ox+min(0,val*260),y-14,abs(val*260),16,c,1)
        a.text(1040,y,f'{val:+.3f}',17,c,650,'end')
    a.text(665,432,'均值',18,INK,650)
    a.text(1040,432,f'{q.delta_tail:+.3f} nat',19,ORANGE,700,'end')
    a.text(39,488,'四个世界配对。每个世界先对 F、E、S、T 等权平均。参数步幅按各臂当前状态配平。没有达到四对同向的判据。',15,MUT)
    a.save('04-end')
def opt():
    a=Art(1080,515,'从真实网页学出的专家比例','下一批训练损失对上一次分配的导数给出更新方向。确认集只用来评估。','05   /   真实网页 NTP · Qwen3-0.6B-Base · 单块 L19 O')
    a.text(39,78,'下一批文本更愿意把这部分更新留给谁？',28,INK,700)
    a.text(39,116,'四条训练流等权。0 表示 X 全给共享层，1 表示全给专家。各模型从 0.5 出发。',18,MUT)
    f=review('alpha')
    info=[('S','权重放大',VIOLET,''),('E','输入能量',ORANGE,'4 3'),('T','跨片迁移',BLUE,'6 3'),('F','频繁使用',TEAL,'')]
    data=[];vals=[]
    for k,name,c,d in info:
        v=f[f.definition.eq(k)].groupby('tokens').alpha.mean()
        data.append((np.r_[0,v.index.values/1e3],np.r_[.5,v.values],c,d));vals.append(v.iloc[-1])
    X,Y=pathplot(a,87,170,534,213,(0,65.536),(0,.65),[.0,.2,.4,.6],lambda y:f'{y:.1f}',[0,16.384,32.768,49.152,65.536],lambda x:f'{x:.1f}',data)
    a.text(350,444,'每条流的训练词元数，千',16,MUT,400,'middle')
    for j,(k,name,c,d) in enumerate(info):
        y=209+j*54
        a.line(689,y-6,726,y-6,c,4,d)
        a.text(745,y,k+'   '+name,18,INK,600)
        a.text(1037,y,f'{vals[j]:.3f}',21,c,680,'end')
    a.text(689,158,'四种选法',17,MUT)
    a.text(1037,158,'最终比例',17,MUT,400,'end')
    a.line(689,173,1037,173)
    a.text(39,488,'终点只是这四条轨迹学到的数。固定比例为 0 的模型，全词元损失仍比自学比例低约 0.000026 nat。',16,MUT)
    a.save('05-alpha')
def signals():
    a=Art(1080,514,'专门化对信号和干扰的影响','共享值为一。比较固定路由的专家相对共享的有效学习信号、有限批次波动和两者的比值。','06   /   真实梯度 · 80 个低热度接收题 · 96 组高热度来源 · 只看 F 选出的 X')
    a.text(39,78,'拆分能改变信号，也能改变波动',28,INK,700)
    a.text(39,115,'各栏都除以同一块共享时的数值。1 表示没变。第一栏与第三栏越高越好，第二栏越低越好。',18,MUT)
    d=real('noise');d=d[d.definition.eq('F')]
    for j,(name,title,col)in enumerate([('reversal','同一事实换序的帮助',TEAL),('noise','其他题带来的波动',ORANGE),('ratio','帮助除以波动',BLUE)]):
        start=82+328*j
        aa=d.pivot(index='block',columns='path',values=name)
        comp=aa.expert/aa.shared
        a.text(start,165,title,18,INK,650)
        for k in [0,1,2]:
            a.line(start+k*90,199,start+k*90,409,MUT if k==1 else FAINT,1,'4 3'if k==1 else'')
            a.text(start+k*90,193,str(k),15,MUT,400,'middle')
        for i,b in enumerate('qkvo'):
            v=comp[b]
            yy=235+50*i
            a.text(start-23,yy,b.upper(),18,INK,700,'middle')
            a.box(start,yy-14,v*90,17,col,2)
            a.text(start+265,yy,f'{v:.2f}×',17,col,650,'end')
    a.line(39,431,1041,431)
    a.text(39,466,'波动按四类关系各抽一组的分层采样计算。比较同一批内来源波动的均方根。',16,MUT)
    a.text(39,494,'比值只描述当前 X 的局部变化，不等于可提高的学习率或训练加速倍数。',16,MUT)
    a.save('06-signal')
if __name__=='__main__':
    mix();opt();signals()
