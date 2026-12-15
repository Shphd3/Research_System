"""Slides for the short oral update. Real measurements, sensitivity replay and roster retrieval are labelled separately."""
import html, json
import numpy as np
import pandas as pd
from readback import w,dest
fig=dest/'figures'
fig.mkdir(exist_ok=True)
T=lambda k:pd.read_csv(w/(k+'.csv'))
D=lambda k:pd.read_csv(dest/(k+'.csv'))
ink='#102e3e';slate='#486475';sea='#006e63';soft='#dbefea';gold='#9c4509';navy='#244d84';grey='#d8e2e7';paper='#fffefa';tint='#eff4f6'
def rect(x,y,dx,dy,c,rad=0):
    s.append(f'<rect x="{x:g}" y="{y:g}" width="{dx:g}" height="{dy:g}" rx="{rad:g}" fill="{c}"/>')
def line(x,y,x2,y2,c=grey,d=1.6,dash='none'):
    s.append(f'<line x1="{x:g}" y1="{y:g}" x2="{x2:g}" y2="{y2:g}" stroke="{c}" stroke-width="{d}" stroke-dasharray="{dash}"/>')
def dot(x,y,r,c):
    s.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{c}"/>')
def text(x,y,a,size=27,c=ink,bold=400,align='start'):
    s.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{c}" font-weight="{bold}" text-anchor="{align}">{html.escape(str(a))}</text>')
def r(x,y,a,size=27,c=ink,bold=400):text(x,y,a,size,c,bold,'end')
def mid(x,y,a,size=27,c=ink,bold=400):text(x,y,a,size,c,bold,'middle')
def header(i,section,title,sub):
    global s,number,name
    name=title;number=i
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 810" width="1440" height="810" role="img" aria-labelledby="ttl desc"><title id="ttl">'+html.escape(title)+'</title><desc id="desc">'+html.escape(sub)+'</desc><style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
    rect(0,0,1440,810,paper)
    rect(48,35,12,28,sea)
    text(75,58,('组会　' if i<4 else '备查　')+section,23,sea,700)
    r(1387,58,'注意力更新与长尾学习       /       '+str(i).zfill(2),22,slate)
    text(48,135,title,46,ink,700)
    text(50,190,sub,26,slate)
def foot(point,src):
    line(48,678,1390,678)
    text(49,728,point,28,sea,700)
    text(49,779,src,21,slate)
    (fig/f'{number:02d}.svg').write_text('\n'.join(s+['</svg>']))
def row(xs,y,data,bold=0,head=False,select=-1,fontsize=27):
    for j,(x,c) in enumerate(zip(xs,data)):
        (r if j else text)(x,y,c,23 if head else fontsize,slate if head else sea if j==select else ink,700 if (bold or j==select) and not head else 500)
def rule(y):line(48,y,1390,y)

def page1():
    z=T('a0-rank8').query("objective=='nll' and relation=='all'").set_index(['ref','mode','block'])
    header(1,'真实测量    /    A0 第 7 层','长尾梯度与复制任务的重叠为 4.39%','同样的 160 个低热度问答题面。先固定热门参照，只改平均顺序。再改为同页复制参照。')
    text(51,255,'公共参照与计算方法',23,slate)
    text(445,255,'联合 QKV 梯度能量占比',23,slate)
    for x,k in zip([1082,1222,1360],'QKV'):r(x,255,k+' 单独',23,slate)
    rule(278)
    for i,(label,ref,unit,col) in enumerate([('热门问答，按关系先平均','qa','mean_grad',navy),('热门问答，逐题算能量','qa','event',navy),('同页复制，逐题算能量','copy','event',sea)]):
        y=339+i*97
        if i==2:rect(44,y-54,1349,85,soft,9)
        text(61,y,label,28,col,700 if i==2 else 500)
        a=z.loc[(ref,unit,'QKV'),'estimate']
        rect(445,y-28,578*a,31,col,3)
        text(459+578*a,y,f'{a:.2%}',29,col,700)
        for x,k in zip([1082,1222,1360],'QKV'):r(x,y,f"{z.loc[(ref,unit,k),'estimate']:.2%}",28,col,600)
    text(52,604,'例　原文问《远大前程》的作者，改成直接抄写 Charles Dickens。正文和目标词保留。',25)
    text(52,647,'热门题也会读证据。复制参照只代表我们选择保护的这项能力。',25)
    foot('将 4.39% 用作 V5 的参数敏感性输入。固定公共坐标在自然语言中仍无法唯一识别。','E05  ·  5 亿、190 亿、370 亿训练词元三阶段等权。每阶段各取 128 个参考题面。联合与各块分别拟合前 8 个方向。')

def page2():
    z=D('E08-sensitivity').query("base=='copy_joint'").set_index(['eps','measure','alternative'])
    header(2,'代回 V5    /    数值模拟','只消除重叠的倍率约为 1.05，完整方案更依赖门槛','共享端取 4.39%。全分含 9 个长尾专家和独立步长。每簇超额交叉熵越小越严，倍率为共享步数除以方案步数。')
    xs=[65,474,764,1040,1368]
    row(xs,254,['每簇上限（nat）','仅消重叠 · 持续','全分 · 首次','全分 · 持续','全分且 V 减半 · 持续'],head=True)
    rule(277)
    def cell(e,m,k,digits=2):
        q=z.loc[e,m,k]
        return f'{q.ratio:.{digits}f}×' if q.both==32 else str(int(q.alternative_n))+'/32 通过'
    for i,e in enumerate([.02,.01,.008,.006,.005,.002]):
        y=323+61*i
        if i in (1,3):rect(46,y-41,1347,56,soft if i==1 else '#fbefdf',5)
        row(xs,y,[f'{e:.3f}',cell(e,'start','isolate',3),cell(e,'first','M'),cell(e,'start','M'),cell(e,'start','Vhalf')],i in (1,3),select=3)
    foot('0.006 时首次达标为 12.30 倍，持续为 2.45 倍。分离后长尾 V 步长减半，持续可达 12.73 倍。','E08  ·  90 簇，32 对随机流。持续按连续 100 步的起点，全程公共上限 0.001。15 万步内未全过时只报通过数。')

def page3():
    z=D('E07-budget')
    header(3,'中文合成验证    /    32 人名册','共享先小步再大步后，只分 QK 仍节省 9.8% 的题量','公共题按姓氏找人。长尾题按职业查找，或同时要求姓氏和职业。固定字段并提供题型，训练独立检索头。')
    text(50,256,'长尾 QK 的更新安排',23,slate)
    text(475,256,'确认步数，圆点代表一条抽样流',23,slate)
    r(1168,256,'中位步数',23,slate);r(1382,256,'中位题数',23,slate)
    rule(278)
    xx=lambda x:464+(x-260)*.98
    for j in [300,400,500,600,700,800]:
        line(xx(j),296,xx(j),547);mid(xx(j),575,j,21,slate)
    for i,(m,lab,col) in enumerate([('shared10','共享，始终乘 10',navy),('ramp','共享，前 100 步乘 10 再乘 20',gold),('split20','只分 QK，始终乘 20',sea)]):
        a=z[z.tag==m]
        y=335+i*88
        text(58,y,lab,26,col,650)
        h=a.confirm.to_numpy()
        line(xx(h.min()),y-9,xx(h.max()),y-9,col,2)
        for j,k in enumerate(sorted(h)):dot(xx(k),y-9+(-1)**j*(8 if j%4<2 else 17),6,col)
        line(xx(np.median(h)),y-35,xx(np.median(h)),y+17,col,5)
        r(1168,y,f'{np.median(h):g}',30,col,700);r(1382,y,f'{a.questions.median():,.0f}',29,col,700)
    text(54,633,'三组均 8/8 通过。共享若始终乘 20，八条流在早期都突破公共误差上限。',26)
    foot('按每对确认步数相除再取中位数，只分 QK 相对共享先小后大为 1.11 倍，八对范围 1.03–1.24 倍。','E07  ·  每步 256 题，24 簇半均方误差连续 100 步 ≤ 0.010。公共误差最多升 0.005，定位最多降 1 个百分点。未计公共预热。')


def page4():
    header(4,'SGD    /    Qwen3-0.6B Base 第 19 层','SGD 先在批内平均。本实验每批每种关系各取一道题','在固定起点，复制题与问答题共用分母 16。取这批四道长尾题的合并梯度，测它在复制方向上的能量占比。')
    for i in range(16):
        x=52+84*i
        rect(x,237,75,64,tint if i<12 else soft,4)
        mid(x+37.5,278,'抄' if i<12 else ['作者','导演','体裁','编剧'][i-12],22,slate if i<12 else sea,650)
    line(52,317,1051,317,slate,2)
    line(1060,317,1387,317,sea,2)
    mid(548,356,'12 道公共题。贡献为这 12 份梯度之和除以 16。',23,slate)
    mid(1225,356,'4 道长尾题，和也除以 16',23,sea,700)
    t=D('E06-batch').pivot(index='metric',columns='block',values='kappa')
    xs=[60,798,971,1153,1368]
    row(xs,417,['同一训练池，每种关系各 28 个题面','Q','K','V','联合 QKV'],head=True)
    rule(433)
    for i,(label,k) in enumerate([('分别计算每道长尾题','per_question_pool'),('按四道一组，遍历所有组合','per_batch_exact'),('按存档中的 1,280 组重排起点梯度','per_batch_stream')]):
        y=482+i*69
        if i==1:rect(45,y-43,1350,60,soft,6)
        row(xs,y,[label]+[f'{t.loc[k,b]:.2%}' for b in ['Q','K','V','QKV']],i==1,select=4)
    foot('在起点，平均信号的重叠为 11.94%，随机波动的重叠为 4.98%。按各自能量加权得 7.00%。','E05 × E06  ·  128 个复制题面，秩 8。四类各抽 1 题有 614,656 种组合。重用起点梯度，未跟踪训练中的变化。')

def page5():
    header(5,'平均迁移与随机波动    /    Qwen3-0.6B Base 第 19 层','起点处，保留其他来源的平均更新有益','固定一半目标信号。另一半依次删除、保留平均更新、保留真实小批更新。三组分母相同。')
    z=T('update-effects').query("block=='QKV' and eta==.0002").set_index('source')
    xs=[63,621,989,1364]
    row(xs,260,['一步更新的来源','平均帮助（nat）','波动代价（nat）','净帮助（nat）'],head=True);rule(282)
    for i,(k,label) in enumerate([('copy','同页复制'),('other','另外三种长尾关系'),('qa','热门问答对照')]):
        q=z.loc[k]
        y=335+i*62
        row(xs,y,[label,f'{q.lost:.6f}',f'{q.noise:.6f}',f'{-q.net:.6f}'],select=3)
    rule(489)
    text(55,539,'同样的长尾更新，多写一次后，再做 64 步复制',28,ink,700)
    for i,(label,v,col) in enumerate([('参数方向保留',.913257,navy),('答案优势保留',.6135,sea)]):
        y=593+53*i
        text(58,y,label,24)
        rect(277,y-21,722,23,tint,4);rect(277,y-21,722*v,23,col,4)
        text(1018,y,f'{v:.2%}',26,col,700)
    foot('复制更新可以平均帮忙，同时让额外一次学习的优势缩小。仅凭重叠大小无法判定干扰。','E06  ·  上表 QKV 单步，步长 0.0002，按未取整数相减。下图比较先写和跳过，4 关系等权、3 条流。两项保留率分母不同。')

def page6():
    header(6,'真实问答拆分    /    Qwen3-0.6B Base 第 19 层','全分更常通过综合门槛，末次整答率仍约为 81%','只更新这一层的参数增量。分开的块各有一套公共参数和一套问答参数。四类问答共用同一条长尾分支。')
    z=T('qa3-endpoints').query("step==160 and rel=='all'").set_index('tag')
    v=T('qa3-sensitivity').query("scale=='primary' and fraction==.75 and w==3")
    passes=v.pivot(index='tag',columns='strict',values='passed')
    p=D('block-parameters').query("experiment=='E06'").set_index('split')
    xs=[59,425,679,904,1137,1375]
    row(xs,257,['参数方案','新增参数','首词元损失 ↓','末次整答率','主条件通过','整答 ≥ 90%'],head=True);rule(279)
    for i,(k,tag) in enumerate([('shared','共享'),('QK','只分 QK'),('V','只分 V'),('all','分 QKV')]):
        y=329+i*65
        if i==3:rect(45,y-43,1350,61,soft,6)
        t=z.loc[k];price=p.loc['QKV' if k=='all' else k]
        row(xs,y,[tag,f"{price.added:,.0f}",f'{t.nll:.3f}',f'{t.strict:.2%}',f"{passes.loc[k,.8]}/8",f"{passes.loc[k,.9]}/8"],i==3,select=4)
    text(52,586,'主条件　损失 ≤ 0.613，整答 ≥ 64/80，每类 ≥ 14/20。每 20 步检查，连续通过 3 次。',25)
    text(52,637,'公共保护　复制损失平均最多升 0.01 nat。升幅超过 0.1 nat 的题目最多 3/66 道。',25)
    foot('预算有限优先比较只分 V。若优先守住全部条件，当前最有支持的是分 QKV。', 'E06  ·  步长 0.0016，取自全分开发结果。每流 160 步，8 条流共用评价题。全分减共享整答率差的 95% 区间为 −5.16 到 +4.53 个百分点。')

def page7():
    header(7,'中文名册拆分    /    匹配长尾步长','放大同样的长尾更新，只分 QK 守住了早期公共误差','单头检索。Q 和 K 各为 96 × 64，V 为 32 × 32。长尾 QK 更新乘 20，V 不加权。四组用相同的 8 条流。')
    p=D('block-parameters').query("experiment=='E07'").set_index('split')
    e=T('roster-dose-summary').query("profile=='read' and budget==.005").set_index('tag')
    xs=[61,395,661,947,1153,1371]
    row(xs,260,['参数方案','独立参数量','新增比例','只看长尾起点','综合通过','确认步数'],head=True);rule(283)
    for i,(k,tag) in enumerate([('shared','共享'),('QK','只分 QK'),('V','只分 V'),('QKV','分 QKV')]):
        y=333+i*67
        a=p.loc[k];h=e.loc[k]
        if k=='QK':rect(45,y-45,1350,61,soft,6)
        row(xs,y,[tag,f'{a.distinct:,.0f}',f'{a.added_fraction:.1%}',f'{h.median_tail:g}',f'{int(h.passed)}/8',f'{h.median_confirm:g}' if h.passed==8 else '未通过'],k=='QK',select=4)
    text(53,597,'共享与只分 QK 的长尾窗口起点中位数都是第 326 步。区别在于前者的公共误差一度越界。',25)
    text(53,642,'共享只在达标窗口检查公共预算也能通过 8/8。这个事后比较放松了原来的全程约束。',25)
    foot('名册任务支持保护早期定位。真实问答的拆分优先级不同，不能把名册结果直接推广到原生模型。','E07  ·  同步长轮 2,000 步。公共风险最多增加 0.005，定位最多降 1 个百分点。与第 3 页的新流对照分开读。')

def page8():
    header(8,'原文与复算    /    误差标准','原文的 30 倍包含理想分组和独立步长','本页沿用 V5 原设公共重叠 65%。按每簇超额交叉熵比较。原文和本轮都用 32 对抽样流。')
    t=T('v5-thresholds').set_index('eps')
    xs=[61,446,768,1077,1373]
    row(xs,257,['上限（nat）','原文持续','本轮首次','本轮持续','本轮 V 减半持续'],head=True);rule(279)
    def show(a,n):
        return f'{a:.2f}×' if n==32 else f'{int(n)}/32 通过'
    for i,e in enumerate([.020,.010,.008,.006,.005,.002]):
        y=322+i*61
        z=t.loc[e]
        if i in (1,3):rect(46,y-41,1347,56,soft if i==1 else '#fbefdf',5)
        row(xs,y,[f'{e:.3f}', show(z.doc_M,z.doc_M_n),show(z.first_ratio,z.first_pass_n),show(z.all_ratio,z.all_pass_n),show(z.Vhalf_ratio,z.Vhalf_pass_n)],i in (1,3),select=3)
    foot('0.010 时，仅去重叠为 2.72 倍，单独比较分组步长前后为 11.31 倍。不同对照的中位数不能相乘。','V5 第 7.7 节与 E08  ·  90 簇，9 个长尾专家。共享模型与分离模型共同使用批量 8,192、公共上限 0.001。')

if __name__=='__main__':
    for p in [page1,page2,page3,page4,page5,page6,page7,page8]:p()

