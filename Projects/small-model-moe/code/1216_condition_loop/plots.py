"""Rebuild the group's figures using copied, verified world tables.
Run python plots.py <report> followed by node render.cjs and python print_art.py.
"""
from paper import *
def fetch(folder,stem):return pd.read_csv(folder/'data'/(stem+'.csv'))
def loadfst(folder,tag):
    return json.loads((folder/'data'/(tag+'.json')).read_text())
def condition(folder,dev=False):
    d=fetch(folder,'p0_dev' if dev else 'p0')
    def get(arm,metric,step=8192):
        a=d[(d.panel=='regular')&(d.subset=='full')&(d.arm==arm)&(d.step==step)]
        return a.set_index('world').sort_index()[metric]*100
    if dev:
        f=Fig('同一任务，哪种提问能让模型跟着换答案？','常规表格  ·  改一个条件，两问都答对才计入  ·  每列是一个独立世界','开发  /  P0',730)
        order=[('分部 · 别名两口令',get('B','branch'),TEAL),('分部 · 本名两口令',get('BD','branch'),TEAL),('物品 · 两口令',get('I','item'),ORANGE),
          ('分部 · 四口令',get('B4','branch'),TEAL),('物品 · 四口令',get('I4','item'),ORANGE),('联合 · 换分部',get('J','branch'),BLUE),
          ('联合 · 换物品',get('J','item'),BLUE),('本名联合 · 换物品',get('JD','item'),PLUM),('独立四层 · 换物品',get('D','item'),PLUM)]
        grid(f,order,'独立开发世界（81731 至 81734）','任务 / 双对率（%）',digits=1,step=48,split=(3,5,7))
        f.foot('每个模型 524,288 次答案监督。不同训练任务分别重训。色深表示双对率，右列给四世界均值。')
        return f.save(folder/'figures','s01_development')
    f=Fig('同样四条口令，模型能跟着哪个条件换答案？','常规表格  ·  每题均有四个不同口令  ·  只换一个条件，原题和新题都答对才计入','图 1  /  P0',570)
    rows=[('仅分部 · 换分部',get('B4','branch'),TEAL),('联合题 · 换分部',get('J','branch'),BLUE),('仅物品 · 换物品',get('I4','item'),ORANGE),('联合题 · 换物品',get('J','item'),BLUE)]
    grid(f,rows,'独立确认世界（81801 至 81812）','任务 / 双对率（%）',digits=0,step=67,split=(2,))
    f.foot('每格 5,896 至 6,144 对题。每模型练 524,288 问。深色代表高，右列给 12 个世界的等权均值。')
    return f.save(folder/'figures','01_conditions')

def learnability(folder):
    d=fetch(folder,'p0_fit_check')
    a=d[(d.stage=='confirm')&(d.arm=='J')].set_index('world').sort_index()
    f=Fig('同一个模型，练过的题也会答错吗？','联合任务  ·  每模型抽查 2,048 道训练题，另测常规 12,288 问和低频 8,192 问','补图 2  /  P0',632)
    rows=[('训练抽样 · 正确',a.fit*100,TEAL),('常规 · 正确',a.acc*100,BLUE),('低频 · 正确',a.rare*100,ORANGE),
          ('常规 · 换分部改口',a.branch_reply_change*100,PLUM),('常规 · 换物品改口',a.object_reply_change*100,PLUM)]
    grid(f,rows,'独立确认世界（81801 至 81812）','题目 / 比例（%）',digits=0,step=65,split=(3,))
    f.foot('同一列为同一模型。改口表示首选词发生变化，两问未必答对。每个模型都保留训练末次读数。')
    f.save(folder/'figures','s02_training')
def sides(folder):
    a=fetch(folder,'p0')
    u=a[(a.step==8192)&(a.arm=='J')&(a.subset=='full')&(a.panel=='rare')].set_index('world').sort_index()
    f=Fig('第四轮给哪条记录高分，能代表模型会答什么吗？','联合任务  ·  每格 8,192 问  ·  四条口令分别按这一轮的匹配分数排序','补图 3  /  P1',636)
    rows=[(f'第 {t} 轮 · 选对行',u['row'+str(t)]*100,BLUE if t!=2 else TEAL) for t in (1,2,3,4)]
    rows.append(('最终 · 答对词',u.acc*100,ORANGE))
    grid(f,rows,'独立确认世界（81801 至 81812）','读数 / 比例（%）',digits=0,step=65,split=(4,))
    f.foot('仅在四条口令之间比匹配分数。最终答案是模型从全部 71 个词中选出的首选词。排名不等于答案。')
    f.save(folder/'figures','s03_rows')
def intervals(v,seed,count):
    q=np.array(v,dtype=float)
    b=np.random.default_rng(seed).choice(q,(20000,len(q)),replace=True).mean(1)
    return np.quantile(b,[.05/(count*2),1-.05/(count*2)])
def bracket(ticks,amount=1):return np.arange(ticks[0],ticks[1]+amount*.05,amount)
def limits(rows,units,extra=1):
    values=np.concatenate([np.array(row[1]) for row in rows])
    return bracket((min(-extra*units,math.floor(min(values)/units)*units),max(extra*units,math.ceil(max(values)/units)*units)),units)

def paired(f,exposed,quality,labels,colors,y1='等待（次）',y2='末三轮稳定率（%）',
           t1=(0,13,26,39,52,65),t2=(0,20,40,60,80,100),u1='次',u2='%',digits1=1,digits2=1,
           region1='A　学得快吗？越低越好',region2='B　最后还记得吗？越高越好',title='训练方式（两图顺序相同）'):
    assert len(exposed)==len(quality)==len(labels)
    f.text(42,132,region1,20,INK,weight=650)
    f.text(581,132,region2,20,INK,weight=650)
    f.line(565,111,565,f.h-122,GRID,1.5)
    for name,x0,x1,values,ytitle,ticks,unit,digits in [
        ('A',100,536,exposed,y1,t1,u1,digits1),('B',657,1094,quality,y2,t2,u2,digits2)]:
        worlds=list(values[0].index)
        assert all(list(z.index)==worlds for z in values)
        distribution(f,values,labels,colors,worlds,ytitle,None,unit=unit,digits=digits,ticks=ticks,
            area=(x0,x1,194,f.h-160),panel=name,legend=False,meanbelow=True)
    f.text(W/2,f.h-76,title,19,INK,'middle',550)
def forest_row(label,data,color,seed,n):
    return (label,data,color,intervals(data,seed,n))
def p2(folder):
    d=fetch(folder,'p2')
    def pair(arm,eta):return d[(d.arm==arm)&(d.rate==eta)].sort_values('world').set_index('world')
    f=Fig('把三句同职业旧例提前，能少练几次例外？','每次例外后练 39 句常规  ·  内容和曝光相同，只换顺序  ·  正值表示第一批练同职业更快','图 4  /  P2',563)
    rows=[forest_row(k,pair('Last',r).wait-pair('First',r).wait,c,121612,3) for k,r,c in
       [('步长 0.06',.06,GRAY),('步长 0.10 · 主比较',.1,TEAL),('步长 0.16',.16,GRAY)]]
    span=max(abs(v) for row in rows for v in row[1])
    step=next(t for t in [.5,1,2,3,4,5,10,15] if span<=3*t)
    ticks=np.arange(-3,4)*step
    forest(f,rows,ticks,'第三批等待 − 第一批等待（每条例外曝光次数）','共享模型',unit='次',digits=2,uncertainty='98.33% 描述区间',left=225,right=836,top=156,step=82)
    f.foot('12 个世界各 42 条，各自练习。主档两组曾达标率均低于 20%。64 次未连续三轮新旧全对，等待记 65。')
    f.save(folder/'figures','04_order')
    r=fetch(folder,'p2_replay')
    a=[r[(r.rate==.10)&(r.arm==name)].set_index('world').sort_index() for name in ['First','Spread','Last']]
    f=Fig('答对一次，练过旧例后还能答对吗？','步长 0.10  ·  每个世界 42 条例外，各练 64 次  ·  测同一条例外换一种问法后的首选','补图 4  /  P2',596)
    paired(f,[100*z.imm for z in a],[100*z.post for z in a],['第一批','各放一句','第三批'],[TEAL,BLUE,ORANGE],
        '例外答对率（%）','例外答对率（%）',t1=(0,20,40,60,80,100),u1='%',region1='A　刚练完例外',region2='B　再练三批旧例之后',title='三句同职业旧例的放置方式')
    f.foot('点为世界，上方为 12 个世界等权均值。每点 2,688 次检查，只看这次例外答对。联合达标要求更高。')
    f.save(folder/'figures','s04_gap')
def p3(folder):
    d=fetch(folder,'p3')
    names=['Dense_0.16','o_Select','k_Select']
    labels=['共享','拆 O-X','拆 K-H'];colors=[BLUE,TEAL,ORANGE]
    by=lambda k:d[d.arm==k].set_index('world').sort_index()
    z=[by(k) for k in names]
    assert (d[~d.arm.str.startswith('Dense')].rate==.16).all()
    f=Fig('把更新分开后，能更快学会并保住旧规则吗？','步长均为开发集选出的 0.16  ·  42 条例外一起练，拆分组另获例外标记  ·  每组 12 个世界','图 5  /  P3',610)
    paired(f,[m.wait for m in z],[m.stable*100 for m in z],labels,colors)
    f.foot('空心点为世界，上方为均值。首次连续三轮新旧全对记第三次，未达标记 65。右图只看最后三轮。')
    f.save(folder/'figures','05_updates')
    f=Fig('分开的是哪一小部分更新，对速度有什么影响？','全部使用相同步长  ·  正值表示比共享模型更早达标  ·  随机与整块对照都是独立重训','补图 5  /  P3',756)
    rows=[]
    for s,key,c in [('O','o',TEAL),('K','k',ORANGE)]:
        for v,k in [('选定方向','Select'),('随机方向','RandomPart'),('打乱例外','Shuffle'),('整个矩阵','Full')]:
            rows.append(forest_row(s+' · '+v,z[0].wait-by(key+'_'+k).wait,c,121612,3))
    lo=max(abs(v) for r in rows for v in r[1]);step=next(s for s in [3,5,7,10,12,15,20,25] if s*3>=lo)
    forest(f,rows,np.arange(-3,4)*step,'共享等待 − 处理等待（每条例外曝光次数）','分配方法',unit='次',digits=1,uncertainty='98.33% 描述区间',left=206,right=854,top=153,step=57)
    f.foot('12 个世界各 42 条，未达标记 65。只检验等待，末段稳定和旧题损失另行核对。随机方向匹配维数。')
    f.save(folder/'figures','s05_parts')
    raw=fetch(folder,'p3_gate')
    a=raw[raw.epoch==64]
    names=['o_Select','k_Select']
    ref=[a[(a.arm==k)&(a.gate==g)].set_index('world').sort_index() for k in names for g in ['trained','default','off']]
    f=Fig('训练好的分支失去例外标记，还能调用吗？','固定第 64 轮的权重  ·  正常使用原门、全部走职业默认、完全关掉分支  ·  只改评估','补图 6  /  P3',608)
    distribution(f,[z.rare*100 for z in ref],['O · 原门','O · 默认','O · 关掉','K · 原门','K · 默认','K · 关掉'],
        [TEAL,GRAY,GRAY,ORANGE,GRAY,GRAY],list(ref[0].index),'例外首选正确率（%）','投影与调用方式',meanbelow=True,legend=False,area=(105,1082,168,458))
    f.foot('空心点为独立世界，每世界 42 条例外。上方为 12 个世界均值。能否学到标记需另测。')
    f.save(folder/'figures','s06_gate')
    curves0=fetch(folder,'p23_p3_curves')
    f=Fig('首次学会和保持学会，是同一件事吗？','每组 12 个世界，每世界同 42 条  ·  左图统计曾经达标，右图每次重新查最近三轮','补图 7  /  P3',608)
    arr=[];lst=[]
    for k in ['ever','stable']:
        data=[]
        for name in ['Dense_0.16','o_Select','k_Select']:
            sub=curves0[curves0.arm==name]
            field='ever' if k=='ever' else 'rolling'
            t=sub.pivot(index='world',columns='epoch',values=field)*100
            data.append(t)
        arr.append(data)
    for i,(x0,x1,what,v) in enumerate([(104,528,'A　到这轮为止曾经连续全对',arr[0]),(654,1080,'B　最近三轮仍然连续全对',arr[1])]):
        f.text(x0,172,what,18,INK,weight=600)
        curves(f,v,np.arange(1,65),labels,colors,['circle','square','diamond'],'规则比例（%）','每条例外累计曝光（次）',[0,20,40,60,80,100],xticks=[1,16,32,48,64],area=(x0,x1,193,452),panel=['ever','rolling'][i],legend=False)
    for j,name in enumerate(labels):
        x=102+j*300
        f.line(x,121,x+44,121,colors[j],3,['','8 5','2 5'][j]);f.dot(x+22,121,5,colors[j],['circle','square','diamond'][j]);f.text(x+56,127,name,18,INK)
    f.foot('两图都是世界等权均值。每次全对要求该例外和同职业旧题都答对。末次的跨世界差异见图 5。')
    f.save(folder/'figures','s07_hold')

def range_pp(rows,unit_min=1):
    m=max(abs(t) for r in rows for t in r[1])
    span=next(s for s in [.25,.5,1,2,3,4,5,8,10,15,20,25,30,35,40,50] if s>=unit_min and s*3>=m)
    return np.arange(-3,4)*span
def p1(folder):
    x=fetch(folder,'p1_guards').set_index('world').sort_index()
    y=fetch(folder,'p0_gates').set_index('world').sort_index()
    a=fetch(folder,'p1_paths')
    g=a[(a.panel=='rare')&(a.axis=='mask')].pivot(index='seed',columns='part',values='dest').sort_index()
    assert list(x.index)==list(g.index)==list(y.index)
    f=Fig('改第三轮的分部信息，第四轮会答得更好吗？','低频联合题  ·  上两行比较跨表分部差与等幅随机扰动，下两行比较按分部选组与逐条取前二','图 2  /  P1',594)
    rows=[forest_row(l,q,c,121608,2)for l,q,c in [
        ('跨表 · 选中新行',x.delta,BLUE),('跨表 · 答出新词',100*(x.move_answer-x.rand_answer),TEAL),
        ('分组 · 选对原行',y.G_minus_F,BLUE),('分组 · 答对原词',100*(g.G-g.F),TEAL)]]
    forest(f,rows,range_pp(rows),'处理比参照多答对或选对多少（百分点）','干预与读数',digits=2,uncertainty='97.5% 描述区间',left=220,right=823,top=153,step=77)
    f.foot('每点为一个世界的 8,192 问。跨表看新口令。分组看原口令。只有 1/12 个世界通过基础门槛。')
    f.save(folder/'figures','02_selection')
def round_data(folder,dataset):
    u=fetch(folder,dataset);sub=u[u.subset=='all']
    def val(k,m='single'):
        return sub[sub.change==k].pivot(index='world',columns='loop',values=m).sort_index()*100
    return val
def round_overview(folder,model='p1'):
    is0=model=='p1'
    fn='p1_rounds' if is0 else 'bind_round_contributions'
    v=round_data(folder,fn)
    f=Fig('只让一轮看见改动，答案会改成新口令吗？','普通四轮模型  ·  同一个新目标，既能由问题换词产生，也能由表内交换口令产生' if is0 else
          '首轮限制两端读取  ·  只把一轮末词能读到的前文换成新版本，其他轮仍读原文',
          ('补图 8' if is0 else '补图 9')+'  /  P1',658)
    for j,(k,name,(x0,x1)) in enumerate([('branch','A　换分部或交换分部对应的口令',(104,525)),('item','B　换物品或交换物品对应的口令',(653,1078))]):
        lab=['只换问题中的词','只换表内的口令']
        val=[v(k),v('code_'+k)]
        f.text(x0,170,name,18,INK,weight=600)
        curves(f,val,[1,2,3,4],lab,[BLUE,ORANGE],['circle','square'],'新目标回答率（%）','唯一能读到改动的轮次',[0,20,40,60,80,100],area=(x0,x1,206,501),panel=k,legend=False)
        for ii,df in enumerate(val):
            for col in df:
                scale=lambda p:501-(501-206)*p/100
                x=x0+(col-1)*(x1-x0)/3
                y=df[col]
                se=np.percentile(y,[25,75])
                u=x+(-9 if ii==0 else 9)
                c=[BLUE,ORANGE][ii]
                f.line(u,scale(se[0]),u,scale(se[1]),c,2,alpha=.7)
                for t in se:f.line(u-4,scale(t),u+4,scale(t),c,1.7)
        if not j:
            for ii,c in enumerate([BLUE,ORANGE]):
                x=104+320*ii;f.line(x,120,x+42,120,c,3,['','8 5'][ii])
                f.dot(x+21,120,5,c,['circle','square'][ii]);f.text(x+55,126,lab[ii],18,INK)
            f.text(780,126,'折线为均值，竖线为四分位距',17,MUTED)
    f.foot('每条曲线为 12 个独立世界、每世界 8,192 问。分母含原本答错的题。没有直接复制供体的末词。')
    f.save(folder/'figures','s08_rounds' if is0 else 's09_bound')
def transfer_panel(folder):
    a=fetch(folder,'p0_transfer')
    u=a[(a.subset=='full')&(a.step==8192)]
    def get(k,panel,m):
        return u[(u.panel==panel)&(u.arm==k)].sort_values('world').set_index('world')[m]*100
    f=Fig('换练习内容、分开同一个词的两种角色，各有多大作用？','上三项比较联合任务的低频题  ·  下三项比较四物品任务的常规题  ·  每项均用 12 个新世界','补图 10  /  P0',710)
    rows=[]
    for lab,p,t,b,k,c in [
        ('改变练习 · 换分部','rare','P','C','branch',TEAL),('零曝光 · 换分部','rare','Zero','J','branch',BLUE),
        ('零曝光 · 换物品','rare','Zero','J','item',BLUE),('分开词嵌入','regular','IU','I4','item',PLUM),
        ('分开物品 K','regular','IK','I4','item',ORANGE),('物品 K 减相邻 K','regular','IK','IKshift','item',ORANGE)]:
        rows.append(forest_row(lab,get(t,p,k)-get(b,p,k),c,121620,6))
    forest(f,rows,range_pp(rows),'处理双对率 − 对照双对率（百分点）','改变的环节',digits=1,uncertainty='99.17% 描述区间',left=228,right=841,top=160,step=66)
    f.foot('两问只改一处且均答对才计入。每题只练一个答案词。零曝光的两项还需分别核对原始正确率和下限。')
    f.save(folder/'figures','s10_transfer')
def first_read(folder):
    v=fetch(folder,'bind_read')
    def get(k,m,t=8192):
        return v[(v.panel=='rare')&(v.arm==k)&(v.step==t)].set_index('world').sort_index()[m]*100
    f=Fig('先让哪几个词相遇，模型更容易选对口令？','同一模型、同样的四轮计算和训练预算  ·  看低频题的两种双对率，先在每个世界内等权平均','图 3  /  P1',719)
    rows=[('普通四轮',get('J','paired'),GRAY),('首轮 · 只限记录',get('Rec','paired'),BLUE),
          ('首轮 · 只限问题',get('Ask','paired'),BLUE),('首轮 · 两端都限',get('Both','paired'),TEAL),
          ('第三轮 · 两端都限',get('Late','paired'),PLUM),('首轮 · 读功能词',get('Filler','paired'),PLUM),
          ('首轮两端 · 零曝光',get('Novel','paired'),ORANGE)]
    grid(f,rows,'独立确认世界（82201 至 82212）','读取范围 / 双对率（%）',digits=0,step=59,split=(1,4,6))
    f.foot('每种切换每世界 4,096 对。前六项低频组合各练 256 次，末项 0 次。已知词位，未告知正确行。')
    f.save(folder/'figures','03_first_read')
    f=Fig('规定了第一次怎么读，训练好后还需要这个规定吗？','固定首轮两端限制模型的权重与测试表  ·  只撤掉某些位置的可见范围限制  ·  两种换词分开评分','补图 11  /  P1',604)
    z=fetch(folder,'bind_withdrawal')
    ds=[z[z.kept==nm].set_index('world').sort_index() for nm in ['Both','Ask','Rec','J']]
    paired(f,[d.branch*100 for d in ds],[d['item']*100 for d in ds],['保持','撤记录','撤问题','全撤'],
        [TEAL,BLUE,ORANGE,GRAY],'分部双对率（%）','物品双对率（%）',t1=(0,20,40,60,80,100),u1='%',region1='A　只改所问分部',region2='B　只改所问物品',title='测试时，撤去第一轮哪个位置的限制？')
    f.foot('每个点为一个世界的 4,096 对低频题。上方为均值。撤掉限制会放入其他词，不能等同于抹去这两个条件。')
    f.save(folder/'figures','s11_withdraw')

def online(folder):
    d=fetch(folder,'online_online')
    key=loadfst(folder,'online_check')['main']
    a=lambda name:d[d.arm==name].sort_values('world').set_index('world')
    labels=['同职\n集中','同职\n分开','按镇','随机']
    colors=[ORANGE,TEAL,BLUE,PLUM]
    f=Fig('识别例外后，哪些例外可以共用一份更新？',
          '从训练历史识别例外  ·  42 条例外占 12 个组，每组 3 或 4 条  ·  固定同一批训练句、方向和步长','图 6  /  P3',618)
    z=[a(k) for k in ['Together','Apart','Town','Random']]
    paired(f,[s.wait for s in z],[s.stable*100 for s in z],labels,colors,title='如何分配已识别的例外（同职指相同职业）')
    f.foot('每点一个独立世界。上方为 12 个世界均值。两项都要求新旧题一起答对。64 次内未达标则等待记 65。')
    f.save(folder/'figures','06_allocation')
    f=Fig('如果不知道哪条是例外，分开写入还有用吗？',
          '同一共享预热  ·  比较按镇分配、首轮后用历史标记再分配，以及知道标记的简单办法','图 7  /  P3',622)
    z=[a(k) for k in [key,'TownBlind','Town','Bias','Suppress']]
    paired(f,[s.wait for s in z],[s.stable*100 for s in z],['共享','只看镇','标记\n再分镇','加偏置','压默认'],
           [GRAY,ORANGE,TEAL,BLUE,PLUM],title='方法（后三项使用同一个历史标记）')
    f.foot('点为世界，上方为 12 世界均值。压默认从共享模型读出，未额外训练。首轮训练后才可访问历史标记。')
    f.save(folder/'figures','07_information')
    f=Fig('按镇分配 O-X，是否比简单办法更早学会？','每一行都用同一份按镇分配的模型作处理  ·  横轴正值代表该模型少等  ·  逐世界配对','补图 12  /  P3',822)
    rows=[]
    for k,n,c in [(key,'调好步长的共享',GRAY),('TownBlind','所有题只按镇',GRAY),('TownRand','随机方向再按镇',PLUM),
       ('Random','等负载随机分组',PLUM),('Bias','按镇加偏置',ORANGE),('BiasSmall','按镇加较小偏置',ORANGE),
       ('Suppress','压低默认物品',ORANGE),('Upweight','标记后加大步长',ORANGE),('Binary','例外共用一组',BLUE)]:
        rows.append(forest_row(n,a(k).wait-a('Town').wait,c,121606,4))
    forest(f,rows,range_pp(rows),'参照等待 − 标记后按镇分配的等待（次）','参照办法',unit='次',digits=1,uncertainty='98.75% 描述区间',left=206,right=851,top=158,step=57)
    f.foot('每点为一个世界的 42 条均值。区间描述世界间波动。主比较与额外对照分开裁定，仍需检查终点质量。')
    f.save(folder/'figures','s12_benchmarks')
    f=Fig('会用一个标记，是否意味着学到了它？','固定 64 轮后的权重  ·  分别按正常分配、按常规处理和去掉整个额外写入重新预测','补图 13  /  P3',610)
    d0=fetch(folder,'online_ablation')
    ref=[d0[(d0.arm==k)&(d0.route==g)].set_index('world').sort_index() for k in ['Town','Apart'] for g in ['native','default','off']]
    distribution(f,[z.rare*100 for z in ref],['按镇 · 原标记','按镇 · 默认','按镇 · 关掉','同职分开 · 原标记','同职分开 · 默认','同职分开 · 关掉'],
        [TEAL,GRAY,GRAY,BLUE,GRAY,GRAY],list(ref[0].index),'例外答对率（%）','分配方式与评估时操作',meanbelow=True,legend=False,area=(105,1090,170,458))
    f.foot('空心点为独立世界，每世界 42 条例外。上方为均值。标记从过去训练文本的固定词位提取。')
    f.save(folder/'figures','s13_lookup')
def dynamics(folder):
    d=fetch(folder,'pair_cross')
    p=fetch(folder,'pair_connected')
    def metric(epoch,kind,key):
        return d[(d.epoch==epoch)&(d.kind==kind)].sort_values('world').set_index('world')[key]
    def scaleticks(vals):
        maximum=max(abs(x) for v in vals for x in v)
        step=10**math.floor(math.log10(maximum))
        unit=next(k*step for k in [.5,1,2,3,4] if k*step*3>maximum)
        return list(np.round(np.arange(-3,4)*unit,7))
    f=Fig('让一个镇学一次例外，会帮助另一个镇吗？','同职业、不同目标物品  ·  固定共享模型，只给来源做一次 O-X 更新  ·  正值为帮助，负值为损伤','图 8  /  P3',608)
    early=[metric(t,'same_diff','benefit_full') for t in [0,32,64]]
    err=[metric(t,'same_diff','errorcos') for t in [0,32,64]]
    lo=min(min(v) for v in err);hi=max(max(v) for v in err)
    scale=np.round(np.linspace(-1,1,5),1)
    paired(f,early,err,['预热后','32 轮','64 轮'],[BLUE,PLUM,ORANGE],y1='目标损失下降（毫纳特）',y2='剩余误差的余弦',
           t1=scaleticks(early),t2=scale,u1='0.001 nat',u2='余弦',digits1=2,digits2=2,
           region1='A　改一次参数后重算另一题的损失',region2='B　两题在剩余输出上的误差是否同向',title='取出共享模型的时点（每次从未改动的权重开始）')
    f.foot('点为世界，上方为 12 世界均值。先在世界内平均所有有向题对。固定步幅 0.16，每个来源句有 14 词。')
    f.save(folder/'figures','08_interactions')
def stricter(folder):
    a=fetch(folder,'p23_through')
    d=[a[a.arm==k].set_index('world').sort_index() for k in ['Dense_0.16','o_Select','o_Shuffle','k_Select']]
    f=Fig('如果要求一直保持到结束，提前量还剩多少？','事后敏感性检查  ·  同一条训练轨迹换计分  ·  两图越低越好  ·  64 次内未达标按 65 计','补图 14  /  P3',610)
    paired(f,[g.wait for g in d],[g.through for g in d],['共享','拆 O-X','错配 O-X','拆 K-H'],[BLUE,TEAL,PLUM,ORANGE],
           '等待（次）','等待（次）',t2=(0,13,26,39,52,65),u2='次',
           region1='A　第一次连续三轮新旧全对',region2='B　连续三轮全对并保持到结束',
           title='训练方式（错配只在例外间打乱专家对）')
    f.foot('空心点为每世界 42 条例外的均值。每组 12 个独立世界。右图更严格，仍看不到训练结束后会怎样。')
    f.save(folder/'figures','s14_duration')
def rare_worlds(folder):
    x=fetch(folder,'p0')
    orig=x[(x.subset=='full')&(x.step==8192)&(x.panel=='rare')&(x.arm=='J')].set_index('world').sort_index()
    v=round_data(folder,'p1_rounds')
    rows=[('原题 · 答对',100*orig.acc,GRAY),
          ('改问 · 原前文',v0:=v('branch','orig')[1],BLUE),
          ('改问 · 仅第一轮',v('branch')[1],BLUE),('改问 · 仅第二轮',v('branch')[2],BLUE),
          ('换口令 · 仅第一轮',v('code_branch')[1],TEAL),
          ('换口令 · 仅第二轮',v('code_branch')[2],TEAL),
          ('换口令 · 仅第四轮',v('code_branch')[4],TEAL)]
    assert np.allclose(v0,v('code_branch','orig')[1]) and len(orig)==12
    f=Fig('两个能答对大多数题的世界，在哪里使用了改动？','只看分部切换  ·  第一行对照原答案  ·  其余行都查同一个新口令，改变的仅是允许读到它的轮次','补图 15  /  P1',734)
    grid(f,rows,'独立确认世界（81801 至 81812）','改动 / 命中率（%）',digits=0,step=56,split=(1,4))
    f.foot('每格 8,192 道低频题。第二行给不作干预时恰好答出新口令的比例。列 09 和 12 的原题正确率最高。')
    f.save(folder/'figures','s15_where')
def horizon(folder):
    d=fetch(folder,'horizon_long')
    f=Fig('观察到 256 次，提前练旧题会缩短等待吗？','三种排法每轮都看同样的 39 句  ·  新世界  ·  正值表示提前或分散有利  ·  步长固定 0.10','图 9  /  P2',691)
    rows=[]
    for t in [64,128,256]:
        w=d[d.epoch==t].pivot(index='world',columns='arm',values='wait').sort_index()
        for key,m,c in [('提前',w.Last-w.First,TEAL),('分散',(w.First+w.Last)/2-w.Spread,BLUE)]:
            rows.append(forest_row(f'{key} · 到第 {t} 次',m,c,121617,3))
    forest(f,rows,range_pp(rows,.5),'平均少用的曝光次数（次 / 例外）','安排与观察期',unit='次',digits=1,uncertainty='98.33% 描述区间',left=216,right=844,top=155,step=65)
    f.foot('主比较在 256 次。12 个世界各 42 条。提前对比推后，分散对比两种集中安排的均值。未达标记上限加一。')
    f.save(folder/'figures','09_horizon')
    q=fetch(folder,'horizon_times')
    f=Fig('分批的影响能延续到下一次例外练习吗？','在第 1、16、32、64、128、255 轮换序后再练例外  ·  左右同一批题，分别看不同历史和相同历史','补图 16  /  P2',608)
    vals=[q[q.history==h].groupby(['world','arm']).imm_next.mean().unstack()*100 for h in ['history','replay']]
    paired(f,*[[v[a] for a in ['First','Spread','Last']] for v in vals],['第一批','各放一句','第三批'],[TEAL,BLUE,ORANGE],
         '例外首选正确率（%）','例外首选正确率（%）',t1=[0,20,40,60,80,100],u1='%',region1='A　每轮都按这套规则练',region2='B　从分散组出发，只改一轮',title='三句同职业旧题的放置方式')
    f.foot('每点是一个世界的 42 条 × 6 个时点。每组 12 个独立世界。只测下一次刚练完例外时的即时状态。')
    f.save(folder/'figures','s16_order_pulse')
def loss_guard(folder):
    d=fetch(folder,'p3')
    x=d.pivot(index='world',columns='arm',values='overall').sort_index()
    f=Fig('末次物品能答对，整句预测也保住了吗？','相对共享步长 0.16  ·  同一留出集，常规权重 97.5%，例外权重 2.5%  ·  正值表示损失增加','补图 17  /  P3',716)
    rows=[forest_row(l,x[k]-x['Dense_0.16'],c,121612,3) for l,k,c in [
      ('共享 · 0.22','Dense_0.22',GRAY),('O-X · 原门','o_Select',TEAL),('O-X · 错配门','o_Shuffle',TEAL),
      ('O · 整块','o_Full',TEAL),('K-H · 原门','k_Select',ORANGE),('K-H · 错配门','k_Shuffle',ORANGE)]]
    span=max(abs(v) for row in rows for v in row[1])
    step=next(dx for dx in [.006,.008,.01,.015,.02,.025,.03,.04,.05,.1,.15] if 3*dx>=span)
    forest(f,rows,np.arange(-3,4)*step,'末轮全句下一词损失差（nat / 词）','训练方式',unit='nat/词',digits=3,uncertainty='98.33% 描述区间',left=200,right=781,top=156,step=67)
    f.foot('预设的平均损失增加上限为 0.010 nat/词。12 个独立世界，每世界 192 句，每句计 14 个预测目标。')
    f.save(folder/'figures','s17_whole')

def structure(folder):
    d=fetch(folder,'bind_crossed')
    def pivot(k):return d.pivot(index='world',columns='mode',values=k).sort_index()*100
    y=pivot('match')
    def dual(a):return (y[a+'branch']+y[a+'item'])/2
    r1,r2=dual('K_addr_'),dual('V_addr_')
    r3,r4=dual('K_code_'),dual('V_code_')
    f=Fig('改分部或物品名，跟着谁改答案？换口令呢？','首轮限制两端  ·  仅第二轮的四个口令位置接受单一供体  ·  供体只改记录里的条件，或只换口令','图 10  /  P1',620)
    paired(f,[r1,r2,dual('natural_addr_')],[r3,r4,dual('natural_code_')],['只取 K','只取 V','整题换入'],[BLUE,TEAL,GRAY],
         '答出新口令（%）','答出新口令（%）',t1=(0,20,40,60,80,100),u1='%',region1='A　只改记录里的分部或物品名',region2='B　只对调表中口令',title='从改表前向中取哪部分？')
    f.foot('每点为一个世界的 8,192 问，分部和物品两种改法等权。上方为 12 个世界均值。整题换入指直接输入新表。')
    f.save(folder/'figures','10_key_value')
    oth=pivot('diagonal')
    v1=(oth.K_addr_branch+oth.K_addr_item)/2
    v2=(oth.V_code_branch+oth.V_code_item)/2
    diff=(oth.double_branch_item+oth.double_item_branch)/2
    both=(y.double_branch_branch+y.double_item_item)/2
    f=Fig('两种改动一起发生，模型会答出第四个口令吗？','换分部选到另一行，换物品取到另一列  ·  两种改动若可组合，应答另一分部的另一件物品','图 11  /  P1',656)
    distribution(f,[oth.native,v1,v2,diff,(oth.natural_branch_item+oth.natural_item_branch)/2],
        ['原题','只换 K','只换 V','K 和 V 分别换','同时改两处的原文'],
        [GRAY,BLUE,TEAL,PLUM,GRAY],list(oth.index),'第四口令命中率（%）','第二轮操作和完整输入对照',meanbelow=True,legend=False,area=(103,1080,168,478))
    f.foot('每个点为一个世界，12 个世界各 8,192 问。两种搭配等权。第四个口令与原题和两种单独改动的答案均不同。')
    f.save(folder/'figures','11_crossed')
    f=Fig('两处改动都沿用同一个条件，答案能改回来吗？','第二轮四个口令位置的 K 来自改记录条件的表，V 来自换口令的表  ·  末词本身未替换','补图 19  /  P1',669)
    rows=[('原题 · 答原词',y.native,GRAY),('同调分部 · 原词',y.double_branch_branch,BLUE),
          ('同调物品 · 原词',y.double_item_item,BLUE),('K 分部 V 物品 · 第四词',y.double_branch_item,TEAL),
          ('K 物品 V 分部 · 第四词',y.double_item_branch,TEAL)]
    grid(f,rows,'独立确认世界（82201 至 82212）','改动 / 正确率（%）',digits=0,step=63,split=(1,3),left=260)
    f.foot('每格 8,192 问。原样输出也能在同轴时保留原词。只有结合异轴结果和单一通路对照，才能解释。')
    f.save(folder/'figures','s19_crossed')
def word_cost(folder):
    u=fetch(folder,'p23_forms');z=u[(u.arm=='o_Select')&(u.form==3)]
    c=z.pivot(index='world',columns='index',values='difference').sort_index()
    a=u[(u.arm=='o_Select')&(u['index']==11)].pivot(index='world',columns='form',values='difference').sort_index()
    f=Fig('整句损失的异常来自哪一个词？','事后按词复算  ·  拆 O-X 减共享 0.16  ·  上图是留出句式，下图只比较第 11 个词 the','补图 18  /  P3',929)
    f.text(60,134,'A　按目标位置比较，12 个世界分别计分',19,INK,weight=600)
    f.dot(707,126,5,TEAL);f.text(724,133,'其他 11 个世界',17,INK)
    f.dot(908,126,6,ORANGE,'diamond',ORANGE);f.text(926,133,'世界 2026122702',17,INK)
    ticks=[-.5,0,1,2,3,3.5]
    s=vaxis(f,110,1086,165,409,ticks,'损失差（nat）')
    xt=['In','镇名',',','the','职业','enters','the','depot','and','collects','the','物品','.','句末']
    for j,k in enumerate(c.columns):
        x=140+j*70
        for idx,(w,v) in enumerate(c[k].items()):
            f.add('held_out',str(k)+' '+xt[j],'difference',w,v,'nat')
            if w!=2026122702:f.dot(x-14+2.6*idx,s(v),3,TEAL,sw=1.3)
        v=c.loc[2026122702,k]
        f.dot(x,s(v),6,ORANGE,'diamond',ORANGE)
        f.text(x,438,xt[j],17,INK,'middle',600 if k==11 else 450)
        f.text(x,460,str(k),16,MUTED,'middle')
        if k==11:f.text(x-14,s(v)+6,f'+{v:.3f}',18,ORANGE,'end',600)
    f.text(562,497,'留出句式的预测目标与词位',19,INK,'middle',550)
    f.text(60,544,'B　第 11 词在四种句式下的偏差',19,INK,weight=600)
    for i,text in enumerate(['visits + receives','visits + collects','enters + receives','enters + collects']):
        x=210+i*242
        s2=vaxis(f,111,1085,562,752,[-.5,0,1,2,3,3.5],'损失差（nat）') if i==0 else s2
        for idx,(w,v) in enumerate(a[i].items()):
            f.add('at11',text,'difference',w,v,'nat')
            if w!=2026122702:f.dot(x+9*(idx-5.5),s2(v),4,TEAL,sw=1.5)
        f.dot(x,s2(a.loc[2026122702,i]),6,ORANGE,'diamond',ORANGE)
        f.text(x,779,text,18,INK,'middle')
        f.text(x,803,'训练中出现' if i!=3 else '留出组合',16,MUTED,'middle',500)
    f.text(561,840,'句式中的两个动词',19,INK,'middle',550)
    f.foot('每点为 150 条常规和 42 条例外的加权平均，组权重为 97.5% 和 2.5%。整句损失再对 14 个位置取均值。')
    f.save(folder/'figures','s18_word')


def isolated(folder):
    a=fetch(folder,'p0_transfer')
    v=a[(a.subset=='full')&(a.step==8192)&(a.panel=='regular')]
    def get(k):
        return v[v.arm==k].set_index('world').sort_index()['item']*100
    f=Fig('同一个物品词在记录和问题里，要不要分开学？','只按物品选口令  ·  五个模型看到完全相同的练习  ·  每次只在问题里更换物品','图 12  /  P0',639)
    rows=[('全部共享',get('I4'),GRAY),('词表 · 复制起点',get('IU'),TEAL),('词表 · 随机起点',get('IR'),BLUE),
          ('物品的 K 独立',get('IK'),ORANGE),('邻词的 K 独立',get('IKshift'),PLUM)]
    grid(f,rows,'独立确认世界（82001 至 82012）','训练方式 / 双对率（%）',digits=0,step=64,split=(1,3))
    f.foot('每列同一组常规题，两问全对才计分。独立词表多 1,536 个数，独立 K 多 9,216 个数。右列为世界等权均值。')
    f.save(folder/'figures','12_roles')
def joint(folder):
    a=fetch(folder,'joint_roles')
    v=a[(a.step==8192)&(a.panel=='rare')]
    def get(k,m='paired'):
        return v[v.arm==k].set_index('world').sort_index()[m]*100
    f=Fig('必须同时读懂两个条件时，分开一种角色还够吗？','每题有两种分部和两种物品  ·  两类问题各算双对率，再等权平均  ·  低频测试表相同','图 13  /  P0',768)
    rows=[('全共享',get('J'),GRAY),('问题 · 分开词表',get('JU'),TEAL),
          ('问题 · 物品 K',get('JK'),ORANGE),('问题 · 邻词 K',get('JS'),PLUM),('问题 · 物品 V',get('JV'),BLUE),
          ('未练 · 全共享',get('Zero'),GRAY),('未练 · 分开词表',get('ZU'),TEAL),('未练 · 物品 K',get('ZK'),ORANGE)]
    grid(f,rows,'独立确认世界（82301 至 82312）','训练方式 / 双对率（%）',digits=0,step=56,split=(1,5))
    f.foot('每格两类各 4,096 对题。前五行每个低频组合练 256 次，后三行完全没见过这 32 个组合。右列为世界等权均值。')
    f.save(folder/'figures','13_joint')
    arms=['J','JU','JK','JS','JV']
    f=Fig('只换分部和只换物品，哪一项先出问题？','原始联合训练  ·  固定低频表，只改问题中的一个条件  ·  左图和右图同一列使用同一组权重','补图 20  /  P0',682)
    paired(f,[get(k,'branch') for k in arms],[get(k,'item') for k in arms],['共享','分词表','物品 K','邻词 K','物品 V'],
           [GRAY,TEAL,ORANGE,PLUM,BLUE],'分部双对率（%）','物品双对率（%）',t1=(0,20,40,60,80,100),u1='%',
           region1='A　只改所问分部',region2='B　只改所问物品',title='问题中独立训练的位置和参数')
    f.foot('点代表 12 个独立世界，各 4,096 对题。上方是世界等权均值。双对率要求两道题均答对。')
    f.save(folder/'figures','s20_dimensions')
def first_paths(folder):
    a=fetch(folder,'isolated_paths')
    b=fetch(folder,'jointpath_paths')
    models=['A','K','V','KV','later','B']
    def series(tab):
        return [tab[tab.model==k].set_index('world').sort_index()['item']*100 for k in models]
    f=Fig('问题里的物品词怎样影响最终口令？','测试时先共用记录词表  ·  只把指定信息换回原模型的读数  ·  只考察换物品的问法','补图 21  /  P0',688)
    paired(f,series(a),series(b),['全关','K','V','K+V','后续','全开'],
           [GRAY,ORANGE,BLUE,TEAL,PLUM,TEAL],'物品双对率（%）','物品双对率（%）',t1=(0,20,40,60,80,100),u1='%',
           region1='A　单物品任务',region2='B　分部和物品联合任务',title='恢复到末词的信息（K、V、K+V 仅在第一轮恢复，后续指第二至四轮）')
    f.foot('每组 12 个独立世界，每世界等距抽取 64 张低频表，共 512 对题。上方为均值。两任务各自训练，世界不配对。')
    f.save(folder/'figures','s21_paths')


def common_ops(folder):
    v=fetch(folder,'shared_shared')
    names=['换分部','换物品','两者都换']
    keys=['branch','item','joint']
    def get(k,t,fld,kind,m='answer'):
        u=v[(v.arm==k)&(v.loop==t)&(v.field==fld)&(v.kind==kind)]
        return u.set_index('world').sort_index()[m]*100
    f=Fig('用常规题学到的变化，能改对低频题的口令吗？','第一轮限制记录和问题  ·  每个世界在 64 张低频表上移入变化，保留所有题  ·  两者都换时必须答对对角格','图 14  /  P1',757)
    rows=[(tag+' · '+label,get('Both',t,k,kind),c) for k,tag in zip(keys,names)
             for t,kind,label,c in [(1,'delta','一轮后',TEAL),(1,'random','等长随机',GRAY),(3,'delta','三轮后',ORANGE)]]
    grid(f,rows,'独立确认世界（82201 至 82212）','新口令命中率（%）',digits=0,step=49,split=(3,6))
    f.foot('每格 1,024 问。变化量只由其他常规表估计。随机对照取 16 次平均。右侧是世界等权均值。')
    f.save(folder/'figures','14_common')
    f=Fig('一次改两个条件，哪些模型答出了第四个词？','第一轮之后  ·  目标始终为不同分部、不同物品的口令  ·  比较两个变化相加与只移入一个变化','补图 22  /  P1',724)
    rows=[]
    for k,lab,c in [('J','全共享',GRAY),('Rec','限记录',BLUE),('Both','限两端',TEAL),('Novel','限两端未练',ORANGE)]:
        stronger=pd.concat([get(k,1,fld,'delta','diagonal') for fld in keys[:2]]+[get(k,1,'joint','random')],axis=1).max(1)
        rows.extend([(lab+' · 两项',get(k,1,'joint','delta'),c),(lab+' · 对照',stronger,GRAY)])
    grid(f,rows,'独立确认世界（82201 至 82212）','第四格命中率（%）',digits=0,step=51,split=(2,4,6))
    f.foot('每格 1,024 问。对照取只换分部、只换物品和等长随机三种命中率中的最大值。每世界单独计算。')
    f.save(folder/'figures','s22_common')


def syntax(folder):
    a=fetch(folder,'syntax_read')
    def get(k,l,m,e='Both'):
        z=a[(a.arm==e)&(a['style']==k)&(a['read']==l)]
        return z.set_index('world').sort_index()[m]*100
    opts=[('原题','base','static',GRAY),('只换记录 · 固定','record','static',BLUE),('只换提问 · 固定','query','static',ORANGE),
          ('只换提问 · 找词','query','lex',TEAL),('全换 · 固定','both','static',ORANGE),('全换 · 找词','both','lex',TEAL),
          ('全换 · 原位置编码','both','align',PLUM),('全换 · 互换编码','both','reverse',PLUM)]
    f=Fig('题意不变，换个语序还能答对吗？','第一轮限制两端的模型  ·  固定指向训练词位，找词则按练习时的词类重新定位  ·  只在测试时改变输入','图 15  /  P1',785)
    grid(f,[(lab,get(k,l,'paired'),c) for lab,k,l,c in opts],'独立确认世界（82201 至 82212）','改写后双对率（%）',digits=0,step=58,split=(1,2,4,6))
    f.foot('每格分部与物品各 512 对题，两类等权。最后两行先找词，再改第一轮五个接收位置用到的位置编码。')
    f.save(folder/'figures','15_reword')
    f=Fig('从未见过的组合，换语序时同样受影响吗？','第一轮限制两端  ·  记录和问题都改写  ·  两任务相同的低频测试表','补图 23  /  P1',675)
    use=[opts[j] for j in (0,4,5,6,7)]
    paired(f,*[[get(k,l,'paired',z) for lab,k,l,c in use] for z in ('Both','Novel')],['原题','固定','找词','还原','互换'],[v[-1] for v in use],
          '双对率（%）','双对率（%）',t1=(0,20,40,60,80,100),u1='%',region1='A　低频组合各练过 256 次',region2='B　低频组合各练过 0 次',title='固定词位、按词找位置、还原或互换训练位置编码')
    f.foot('每点是一个世界。改写前后是同样的四个口令。每世界分部和物品各 512 对问题，两类等权。')
    f.save(folder/'figures','s23_syntax')
def position_paths(folder):
    a=fetch(folder,'location_read')
    def get(k,arm,m='paired'):
        z=a[(a.arm==arm)&(a.kind==k)]
        return z.set_index('world').sort_index()[m]*100
    keys=['new','K','V','old','mean','none']
    f=Fig('知道两个词在哪里以后，位置变化从哪一路影响答案？','只改提问语序  ·  记录不动，第一轮末词始终只看两个正确条件  ·  用训练位置编码分别修正 K 或 V','图 16  /  P1',684)
    paired(f,*[[get(k,m) for k in keys] for m in ('Both','Novel')],['新位置','只改 K','只改 V','两路','共用','清零'],
           [GRAY,ORANGE,BLUE,TEAL,PLUM,GRAY],'双对率（%）','双对率（%）',t1=(0,20,40,60,80,100),u1='%',
           region1='A　低频组合各练过 256 次',region2='B　低频组合各练过 0 次',title='改写时位置编码的处理方式')
    f.foot('每点为一个世界。两路都改回旧编码。共用将两词位置都设为旧编码均值。清零只去掉首次读取的位置项。')
    f.save(folder/'figures','16_positions')
    f=Fig('哪种位置修正能复原第一轮的注意力？','普通低频训练 · 改写问题  ·  对物品分配的权重与原问句相差多少，逐题取绝对值后平均','补图 24  /  P1',734)
    opts=[('新位置','new',GRAY),('只改 K','K',ORANGE),('只改 V','V',BLUE),('两路旧位置','old',TEAL),('旧位置互换','swap',PLUM),
          ('共用均值','mean',PLUM),('都用位置 37','at37',GRAY),('都用位置 40','at40',GRAY),('位置清零','none',ORANGE)]
    grid(f,[(label,get(k,'Both','weight_error'),c) for label,k,c in opts],
            '独立确认世界（82201 至 82212）','处理 / 权重差（百分点）',unit='百分点',digits=1,step=47,split=(4,6))
    f.foot('每格 1,024 问。数值越小，物品与分部的权重分配越接近原题。权重相同仍可能读到不同的内容。')
    f.save(folder/'figures','s24_position_weights')


def marked_guard(folder):
    ref=loadfst(folder,'online_check')['main']
    d=fetch(folder,'online_online')
    x=d.pivot(index='world',columns='arm',values='overall').sort_index()
    f=Fig('分开写入后，整句预测的代价有多大？','训练结束时整句的预测损失  ·  正值代表处理更差  ·  全句都计分，常规占 97.5%，例外占 2.5%','补图 29  /  P3',714)
    cfg=[('分开 − 集中','Apart','Together',TEAL),('按镇 − 分开','Town','Apart',BLUE),
         ('按镇 − 共享','Town',ref,BLUE),('只看镇 − 共享','TownBlind',ref,ORANGE),('分开 − 共享','Apart',ref,TEAL),
         ('压默认 − 共享','Suppress',ref,PLUM)]
    rows=[forest_row(l,x[a]-x[b],c,121606,4) for l,a,b,c in cfg]
    span=max(abs(v) for row in rows for v in row[1])
    step=next(dx for dx in [.004,.006,.008,.01,.015,.02,.025,.03,.04,.05,.1,.15,.2,.25,.4,.5] if 3*dx>=span)
    forest(f,rows,np.arange(-3,4)*step,'处理减参照的平均损失（nat / 词）','处理与参照',unit='nat/词',digits=3,uncertainty='98.75% 描述区间',left=200,right=781,top=156,step=67)
    f.foot('前四行按各自参照检查上限 +0.010 nat/词。后两行为补充。每个世界都用相同的 192 个留出句，每句 14 词。')
    f.save(folder/'figures','s29_guard')
    a=fetch(folder,'online_through')
    d=[a[a.arm==k].set_index('world').sort_index() for k in [ref,'Together','Apart','Town','Suppress']]
    f=Fig('哪种分组能让已经学会的例外保持到最后？','事后核对  ·  所有方法都要求例外和同职业常规一起答对  ·  两图越低越好  ·  未达标记 65','补图 30  /  P3',631)
    paired(f,[g.wait for g in d],[g.through for g in d],['共享','集中','分开','按镇','压默认'],[GRAY,ORANGE,TEAL,BLUE,PLUM],
           '等待（次）','等待（次）',t2=(0,13,26,39,52,65),u2='次',
           region1='A　第一次连续三轮新旧全对',region2='B　连续三轮全对并保持到结束',
           title='更新或读出方式（集中与分开指同一职业的例外，除共享外都用历史标记）')
    f.foot('每点为一个世界的 42 条规则，横线和数字为 12 世界均值。压默认只改共享模型的读出。')
    f.save(folder/'figures','s30_duration')
def last_local(folder):
    p=fetch(folder,'pair_connected')
    a=p[p.epoch==64].pivot(index='world',columns='route',values='value').sort_index()
    assert set(p.n)=={42*41}
    f=Fig('只看最后一步，能解释分组效果吗？','把几种分配放在同一份共享权重上  ·  只模拟一次标记例外对其他例外产生的 O-X 更新  ·  正数为帮助','补图 31  /  P3',648)
    rows=[a[c] for c in ['Together','Apart','Random','Town']]
    scale=max(abs(v) for r in rows for v in r)
    step=next(z*10**math.floor(math.log10(scale)) for z in [.5,1,2,3,4] if z*10**math.floor(math.log10(scale))*3>=scale)
    distribution(f,rows,['同职业集中','同职业分开','等负载随机','按镇'],[ORANGE,TEAL,PLUM,BLUE],list(a.index),
                 '平均目标损失下降（毫纳特）','在第 64 轮共享模型上模拟的分配方式',unit='0.001 nat',digits=4,ticks=np.round(np.arange(-3,4)*step,9),legend=False,meanbelow=True,area=(122,1080,166,486))
    f.foot('每世界计 42 × 41 个有向对。不同组的作用按零计。每点一个世界，横线和数值为 12 个世界的均值。')
    f.save(folder/'figures','s31_local')
def reference_memory(folder):
    u=fetch(folder,'pair_lookup').set_index('world').sort_index()
    m=fetch(folder,'online_metadata').set_index('world').sort_index()
    assert list(m.index)==list(u.index) and (u.n==192).all()
    f=Fig('这个任务留给直接记忆多少机会？','过去见过镇和职业，就记录最后一次读到的物品  ·  更换措辞但保留条件  ·  假定已知三个字段位置','补图 32  /  P3',534)
    rows=[('首轮条件覆盖',m.unique_keys*100/192,BLUE),('直接查表答对',u.correct*100/u.n,TEAL)]
    grid(f,rows,'独立确认世界（2026122901 至 2026122912）','检查项 / 比例（%）',digits=0,step=85)
    f.foot('第一行只计第一轮。第二行先读预热，再读第一轮。每格分母均为 192。查表保存完整答案，路由只存例外标记。')
    f.save(folder/'figures','s32_lookup')

def one_example(folder):
    a=loadfst(folder,'rules_e05')
    r=a['rules'][0]; world=a['world']
    assert (world,r['cell'],r['n_regular'])==(2026122701,6,9)
    by={t['arm']:t for t in r['runs']}
    names=[('共享 0.16','Dense_0.16'),('共享 0.22','Dense_0.22'),('拆 O-X','o_Select'),('拆 K-H','k_Select'),('拆整个 O','o_Full')]
    f=Fig('同为第 32 次学会，后来还会再错吗？','第一套确认规则的第一条例外  ·  Alder 的 farmer 领取 medicine  ·  其余 9 个常规镇仍应答 rake','补图 28  /  P3',654)
    left=179;w=12.75;top=183;gap=60
    f.text(40,143,'更新方式',18,MUTED,weight=550)
    f.text(1042,143,'首次达标',18,MUTED,'middle',550)
    for x,c,l in [(190,TEAL,'新旧题都答对'),(394,'#e0e8f1','例外答错')]:
        f.rect(x,126,14,20,c,1,2);f.text(x+24,143,l,18,INK)
    f.dot(562,136,6,DARK,'diamond',fill=WHITE)
    f.text(578,143,'首次连续三轮都对',18,INK)
    f.line(765,137,790,137,ORANGE,2.8)
    f.text(800,143,'第 40 次',18,INK)
    H=top+gap*5
    def xx(j):return left+w*(j-.5)
    for t in (1,8,16,24,32,40,48,56,64):
        f.line(xx(t),top-10,xx(t),H+4,GRID,1.4)
        f.text(xx(t),H+31,t,18,MUTED,'middle')
    for j,(lab,arm) in enumerate(names):
        s=by[arm];y=top+j*gap
        assert len(s['pred'])==65 and sum(s['wrong'])==0
        ok=[a['vocab'][k]==r['actual'] for k in s['pred']]
        wait=next(i for i in range(3,65) if all(ok[i-2:i+1]))
        assert wait==s['wait']
        f.text(left-19,y+34,lab,20,INK,'end',530)
        f.text(1042,y+34,wait,21,DARK,'middle',650)
        for t in range(1,65):
            f.add('example',t,lab,world,int(ok[t]),'0/1')
            f.rect(xx(t)-.42*w,y+11,.84*w,34 if ok[t] else 18,TEAL if ok[t] else '#e0e8f1',1,1.5)
        f.dot(xx(wait),y+28,6,DARK,'diamond',fill=WHITE,sw=2.6)
    f.line(xx(40)-w/2,top-6,xx(40)-w/2,H-6,ORANGE,2)
    f.line(xx(40)+w/2,top-6,xx(40)+w/2,H-6,ORANGE,2)
    assert a['vocab'][by['k_Select']['pred'][40]]=='violin' and a['vocab'][by['o_Select']['pred'][40]]=='medicine'
    f.text((left+xx(64))/2,566,'这条例外在训练中出现的次数（次）',20,INK,'middle',550)
    f.foot('每格来自一轮末的留出措辞。五种方法的 9 道同职业旧题始终全对。这是一条例外，平均效果另看图 5。')
    f.save(folder/'figures','s28_example')

def two_colors(folder):
    a=fetch(folder,'p0')
    x=a[(a.panel=='regular')&(a.subset=='full')&(a.step==8192)]
    def get(arm,k):return x[x.arm==arm].set_index('world').sort_index()[k]*100
    f=Fig('只剩两种口令时，模型会对该变的词作出反应吗？','两种训练都看四条记录  ·  两行共用一个口令  ·  改有关词应该换答案，改无关词应保持原答案','补图 27  /  P0',744)
    rows=[]
    for label,arm,k,t in [('按分部','B','branch','item'),('按物品','I','item','branch')]:
        for name,src,c in [('有关双对',k,TEAL),('无关双对',t,BLUE),('有关换答',k+'_change',PLUM),('无关换答',t+'_change',ORANGE)]:
            rows.append((label+' · '+name,get(arm,src),c))
    grid(f,rows,'独立确认世界（81801 至 81812）','任务 · 指标（%）',step=53,digits=0,split=(2,4,6))
    f.foot('双对要求两问都对。换答只看首选是否变了。按分部共 26,456 对，按物品共 26,408 对。每个世界等权。')
    f.save(folder/'figures','s27_two')

def readiness(folder):
    d=fetch(folder,'p0_transfer')
    x=d[(d.panel=='regular')&(d.subset=='full')&(d.step==8192)]
    labels=[('四个口令','J',BLUE),('必须看分部','P',TEAL),('可忽略分部','C',PLUM),('不练目标格','Zero',ORANGE)]
    f=Fig('少见组合答得不好，模型平时能做这道题吗？','每个模型学习 524,288 个答案词  ·  相同常规测试表  ·  每列 12 个独立世界  ·  横线与上方数字为均值','补图 26  /  P0',651)
    series=[x[x.arm==k].set_index('world').sort_index().acc*100 for _,k,_ in labels]
    distribution(f,series,[r[0] for r in labels],[r[2] for r in labels],list(series[0].index),
                 '常规题正确率（%）','联合题的训练方式',lines=[(70,ORANGE,'预设门槛 70%')],legend=False,meanbelow=True)
    assert [(v>=70).sum() for v in series]==[3,1,1,0] and set(x[x.arm.isin(['J','P','C','Zero'])].groupby('arm').n.sum())=={147440}
    f.foot('每组共 147,440 问。四种方法分别有 3、1、1、0 个世界达到门槛。第二、三组仅交换部分常规练习中的口令。')
    f.save(folder/'figures','s26_ready')

def late_charts(folder):
    d=fetch(folder,'late_read')
    def get(arm,mode,kind='answer'):
        return d[(d.arm==arm)&(d['mode']==mode)&(d.kind==kind)].set_index('world').sort_index().rate*100
    f=Fig('读到口令之后，可以直接停止吗？','先用同一个输出层在每轮结束时报词，再单独撤掉末词的更新  ·  低频保留题，每个世界 8,192 问','图 17  /  P1',717)
    modes=['after1','after2','after3','after4','noA2','noA34','noF34']
    def list_modes(arm):return [get(arm,k) for k in modes]
    paired(f,list_modes('Both'),list_modes('Rec'),['一轮','二轮','三轮','四轮','−A2','−A34','−F34'],
           [GRAY,BLUE,PLUM,TEAL,ORANGE,ORANGE,BLUE],'正确率（%）','正确率（%）',t1=(0,20,40,60,80,100),u1='%',
           region1='A　首轮要求两端各读两个条件',region2='B　首轮只要求记录读两个条件',title='报词轮次或撤除项（− 表示撤除，A 为注意力，F 为前馈，34 表示第 3 和 4 轮）')
    f.foot('每个点对应一个世界。横线和数值为 12 世界均值。撤除仅改最后一个词，后续照常计算到第四轮。')
    f.save(folder/'figures','17_later')
    f=Fig('在已经会答题的模型上，先按分部留两条记录有用吗？','深色表示正确率更高  ·  依次看第四轮选中的口令位置和真正报出的口令  ·  每格 8,192 问','补图 25  /  P1',773)
    rows=[]
    for name,arm in [('两端','Both'),('记录','Rec')]:
        for lab,k in [('选行','row'),('报词','answer')]:
            for alg,id,c in [('逐行','F',GRAY),('分组','G',TEAL)]:
                rows.append((name+' · '+lab+' · '+alg,get(arm,id,k),c))
    grid(f,rows,'独立确认世界（82201 至 82212）','筛法与命中率（%）',digits=0,step=56,split=(2,4,6))
    f.foot('两端或记录指第一轮的限制。两种筛法都用第三轮打分，各留两条，第四轮由同一模型继续运行。')
    f.save(folder/'figures','s25_filter')

def mason(folder):
    src=loadfst(folder,'rules_e06')
    rules=[k for k in src['rules'] if k['job']=='mason']
    assert [q['cell'] for q in rules]==[9,169] and all(q['n_regular']==10 for q in rules)
    policy=fetch(folder,'same_by_policy')
    w=src['world'];assert w==2026122901
    sub=policy[(policy.world==w)&(policy.a==9)&(policy.b==169)].set_index('policy')
    assert sub.loc['Together','same']==1 and sub.loc['Apart','same']==0
    colors={'bricks':'#d6e0ed','drill':TEAL,'needle':ORANGE}
    f=Fig('两个镇需要不同物品，模型报的是同一个词吗？',
          '同一职业 mason  ·  常规领砖  ·  Alder 应领电钻，Kent 应领针  ·  每格为该轮末模型实际首选','图 18  /  P3',704)
    left=202;step=12.65
    for x,(word,c),txt in zip([210,403,593],colors.items(),['砖  bricks','电钻  drill','针  needle']):
        f.rect(x,118,19,19,c,1,2);f.text(x+29,135,txt,19,INK)
    f.text(left-15,135,'分配与城镇',19,MUTED,'end')
    f.text(1047,135,'达标',19,MUTED,'middle')
    top=163
    def pos(t):return left+step*(t-.5)
    for t in [1,8,16,24,32,40,48,56,64]:
        f.line(pos(t),top-9,pos(t),top+417,GRID,1.3)
        f.text(pos(t),top+445,t,18,MUTED,'middle')
    for j,(arm,tag) in enumerate([('D22','共享'),('Together','集中'),('Apart','分开'),('TownBlind','按镇')]):
        y=top+j*108
        f.text(33,y+51,tag,20,DARK,weight=640)
        for i,rule in enumerate(rules):
            q=next(r for r in rule['runs'] if r['arm']==arm)
            v=y+i*43;lab=rule['town'];f.text(left-17,v+29,lab,20,INK,'end')
            assert sum(q['wrong'])==0
            predicted=[src['vocab'][r] for r in q['pred'][1:]]
            ok=[p==rule['actual'] for p in predicted]
            first=next((i for i in range(3,65) if all(ok[i-3:i])),65)
            assert first==q['wait']
            f.text(1047,v+30,first if first<65 else '未达',19,MUTED if first==65 else DARK,'middle',640)
            for t,p in enumerate(predicted,1):
                f.rect(pos(t)-step*.47,v+4,step*.94,34,colors[p])
                f.add(arm,lab,p+' · '+str(t),w,t,'次')
        if j!=3:f.line(31,y+95,1091,y+95,GRID,1.2)
    f.text(609,636,'每条例外已练习次数（次）',20,INK,'middle',550)
    f.foot('世界 2026122901 的第一条例外和同职业另一条。10 道旧题都答对。达标列给出首次连续三轮答对的结束轮。')
    f.save(folder/'figures','18_mason')
def same_read(folder,unmarked=False):
    base='unmarked' if unmarked else 'same'
    data=fetch(folder,base+'_worlds')
    d=data[data.period=='end']
    if unmarked:
        labs=['原 · 同组','原 · 异组','换 · 同组','换 · 异组']
        keys=[(r,v) for r in ['Native','Rotated'] for v in ['same','different']]
        nn=fetch(folder,'unmarked_eligible').groupby('rule').varying.sum()
        sub=f'同一题对在三次随机分组间切换  ·  原规则 {nn.Native} 对，交换规则 {nn.Rotated} 对  ·  无例外标记'
        title='随机分在同一组，会更容易报出同一个错词吗？'
        label='图 25  /  P3';file='25_same_random'
        xt='同职业、答案不同的题对（原为原规则，换为交换规则）'
        note='末三轮，每点一个世界。先平均同一题对的相应分组，再平均题对。两次分配间其他组员也会改变。'
        colors=[ORANGE,BLUE,ORANGE,TEAL]
    else:
        labs=['集中','分开']
        keys=[('Marked','same'),('Marked','different')]
        sub='有历史标记  ·  同职业且答案不同的 573 对中，取集中时同组的 291 对  ·  看最后三轮'
        title='分开后，两个镇的回答只是不再相同，还是都对了？'
        label='图 19  /  P3';file='19_same_job'
        xt='同一批题对在两套训练中的分配（其余组员也改变）'
        note='默认词由常规题确定。每点一个世界，先对每对取末三轮均值，再平均题对和世界。不同题对可能共用同一题。'
        colors=[ORANGE,TEAL]
    def get(group,what):
        rule,cond=group
        return 100*d[(d.rule==rule)&(d.group==cond)].set_index('world').sort_index()[what]
    f=Fig(title,sub,label,637)
    paired(f,*[[get(g,k) for g in keys] for k in ['same_nondefault','both_right']],labs,colors,
        '同答非默认词（%）','两条都答对（%）',t1=(0,20,40,60,80,100),u1='%',
        region1='A　同一个非默认词，至少一题错',region2='B　两条都答出各自的例外物品',title=xt)
    f.foot(note);f.save(folder/'figures',file)
    if unmarked:return
    groups=keys+[('Marked','together_other'),('Marked','apart_other')]
    f=Fig('一直在不同组的题对，能否排除组员变化的影响？','每个世界按集中训练时这对题是否同组分两类。第一类 291 对，第二类 282 对  ·  两类都比较两种训练结果','补图 33  /  P3',730)
    rows=[]
    for field,tag in [('same_nondefault','同词'),('both_right','都对')]:
        for i,(lab,x) in enumerate(zip(['同组 · 集中','同组 · 分开','异组 · 集中','异组 · 分开'],groups)):
            rows.append((tag+' / '+lab,get(x,field),[ORANGE,TEAL,PLUM,BLUE][i]))
    grid(f,rows,'确认世界（2026122901 至 2026122912）','末三轮均值（%）',step=51,digits=0,split=(2,4,6))
    f.foot('同词指两个镇同时给出同一非默认词。都对指两题同时正确。异组在两套训练中均未共用该分支。')
    f.save(folder/'figures','s33_other_pairs')
def first_lasting(folder):
    d=fetch(folder,'online_online_cells')
    def pair(f):return d.pivot(index=['world','cell'],columns='arm',values=f)
    r=pair('wait');delta=r.Together-r.Apart;ok=pair('stable')
    assert len(delta)==504
    f=Fig('平均等待缩短，意味着每条例外都更快吗？','同样的 504 条例外，逐条配对比较。左图按首次达标的次数差计数，右图按最后三轮是否通过计数','补图 34  /  P3',691)
    co=['≥30','15–29','5–14','1–4','相同','1–4','5–14','15–29','≥30']
    for (w,k),a in delta.items():f.add('A',str(k),'集中等待减分开等待',w,a,'次')
    # Explicit symmetric bins, with negative magnitudes counted on the left.
    counts=[int((delta<=-30).sum()),int(delta.between(-29,-15).sum()),int(delta.between(-14,-5).sum()),int(delta.between(-4,-1).sum()),int((delta==0).sum()),int(delta.between(1,4).sum()),int(delta.between(5,14).sum()),int(delta.between(15,29).sum()),int((delta>=30).sum())]
    assert sum(counts)==len(delta)
    f.text(38,132,'A　首次通过时间变化',21,DARK,weight=650)
    f.text(625,132,'B　末三轮联合通过状态',21,DARK,weight=650)
    f.line(593,108,593,604,GRID)
    ymax=25*math.ceil((max(counts)+12)/25)
    sy=vaxis(f,91,568,206,508,range(0,ymax+1,25),'例外数（条）')
    for label,c,x in [(f'变晚 {sum(counts[:4])} 条',ORANGE,190),('不变',GRAY,330),(f'变早 {sum(counts[5:])} 条',TEAL,467)]:
        f.text(x,175,label,17,c,'middle',600)
    for j,n in enumerate(counts):
        x=91+477*(j+.5)/9
        c=ORANGE if j<4 else (GRAY if j==4 else TEAL)
        f.rect(x-19,sy(n),38,sy(0)-sy(n),c,.96)
        f.text(x,sy(n)-9,n,18,c,'middle',600)
        f.text(x,533,co[j],16,INK,'middle')
    f.text(330,592,'分开后早或晚多少次（次）',19,DARK,'middle',560)
    labels=['集中时未过','集中时通过']
    for j in range(2):
        x=757+160*j
        f.text(x+77,196,['分开后未过','分开后通过'][j],18,INK,'middle')
        f.text(742,303+j*145,labels[j],18,INK,'end')
        for k in range(2):
            sel=ok[(ok.Together==j)&(ok.Apart==k)]
            count=len(sel)
            c=[[GRAY,TEAL],[ORANGE,BLUE]][j][k]
            f.rect(757+160*k,216+145*j,154,139,c,.14,4)
            f.text(834+160*k,300+145*j,count,37,c,'middle',650)
            for (w,arm_id),a in sel.iterrows():f.add('B',str(arm_id),f'{j}→{k}',w,1,'条')
    f.text(852,558,'各格为例外条数，共 504 条',18,MUTED,'middle')
    f.foot('末三轮要求例外和同职业旧题一起通过。两边都未首次达标记相同。相同问法、同一例外、12 世界各 42 条。')
    f.save(folder/'figures','s34_transitions')

def scope_charts(folder):
    d=fetch(folder,'scope_read')
    u=d[(d.step==8192)&(d.panel=='rare')].set_index(['arm','world']).sort_index()
    labs=[('J','全部前文',GRAY),('Pad','两个固定词',ORANGE),('Rec','分部与物品',TEAL),('Row','本行七词',BLUE),
          ('ZeroRec','未练 · 两个条件',TEAL),('ZeroRow','未练 · 本行七词',BLUE)]
    f=Fig('第一轮，每条口令需要看见哪些词？','独立复核  ·  只改口令位置第一轮能看的前文  ·  每个模型练习相同题数，问题端从头到尾开放','图 20  /  P0',693)
    grid(f,[(lab,100*u.loc[k].paired,c) for k,lab,c in labs],'独立确认世界（82401 至 82412）','可见词 / 双对率（%）',digits=0,step=62,split=(2,4))
    f.foot('每格 8,192 问，换分部与换物品等权。前四行每个低频组合练 256 次。末两行训练时整表不含该组合。')
    f.save(folder/'figures','20_scope')
    z=fetch(folder,'scope_crossed')
    y=z.pivot(index='world',columns='mode',values='match').sort_index()*100
    def dual(kind):return (y[kind+'branch']+y[kind+'item'])/2
    diag=z.pivot(index='world',columns='mode',values='diagonal').sort_index()*100
    f=Fig('一个改条件，一个换口令，模型能拼出第四个答案吗？','只限记录首轮看两个条件  ·  在第二轮末词读取四条记录时，分别替换 K、V  ·  测完整词表首选','图 21  /  P1',785)
    rows=[('改条件 · 换 K',dual('K_addr_'),BLUE),('改条件 · 换 V',dual('V_addr_'),TEAL),
        ('换口令 · 换 K',dual('K_code_'),BLUE),('换口令 · 换 V',dual('V_code_'),TEAL),
        ('改不同条件 · 第四词',(y.double_branch_item+y.double_item_branch)/2,PLUM),
        ('改同一条件 · 原词',(y.double_branch_branch+y.double_item_item)/2,ORANGE),
        ('仅换 K · 第四词',(diag.K_addr_branch+diag.K_addr_item)/2,GRAY),
        ('仅换 V · 第四词',(diag.V_code_branch+diag.V_code_item)/2,GRAY)]
    grid(f,rows,'独立确认世界（82401 至 82412）','改动 / 命中率（%）',digits=0,step=56,split=(2,4,6),left=244)
    f.foot('前四行看是否答出单独改表后的正确口令。后四行看标明的目标。每格 8,192 问，两种交换方向等权。')
    f.save(folder/'figures','21_cross_scope')
    f=Fig('没练过或放宽到整行，两个条件各自还有效吗？','对相同题目单独切换分部和物品  ·  每格比较同一条件的成对回答，两问都必须答对','补图 35  /  P0',828)
    rows=[]
    for k,lab,c in labs[2:]:
        rows.extend([(lab+' · 分部',100*u.loc[k].branch,c),(lab+' · 物品',100*u.loc[k]['item'],c)])
    grid(f,rows,'独立确认世界（82401 至 82412）','双对率（%）',digits=0,step=62,split=(2,4,6),left=265)
    f.foot('常规和低频题都过七成才算该世界合格。保留效果还要求两项差的区间下限各高于 −5 个百分点。')
    f.save(folder/'figures','s35_scopes')
    data=round_data(folder,'scope_paths')
    labels=['第一轮','第二轮','第三轮','第四轮']
    f=Fig('末词只在某一轮读到变化，哪一轮能使答案跟着变？','只限记录首轮看两个条件  ·  对每个问题保留原文计算，只让末词的一次读取用新前文','补图 36  /  P1',633)
    values=[(data(s+'branch')+data(s+'item'))/2 for s in ['','code_']]
    paired(f,*[[t[n] for n in range(1,5)] for t in values],labels,[ORANGE,TEAL,BLUE,PLUM],
        '新口令命中率（%）','新口令命中率（%）',t1=(0,20,40,60,80,100),u1='%',
        region1='A　换问题中的一个词',region2='B　在记录中交换口令',title='末词读取新前文的唯一轮次')
    f.foot('每个点一个世界，每世界 8,192 问。两条件等权。后面各轮仍会处理已改变的末词状态。')
    f.save(folder/'figures','s36_pace')

def prefix_charts(folder):
    df=fetch(folder,'prefix_worlds')
    rules=['Native','Rotated']
    worlds=df.set_index(['rule','arm','world']).sort_index()
    gates=fetch(folder,'prefix_gates').set_index(['rule','arm','world']).sort_index()
    def take(a,f,s='wait',d=worlds):
        v=d.loc[(rules[a],f)][s]
        assert len(v)==12
        return v
    def across(d,k,keys,fac=1):
        return [[take(a,f,k,d)*fac for f in keys] for a in [0,1]]
    sets=['D22','Rand','Col','Town','TownRandom']
    labels=['共享','随机分','同职分开','按镇','换方向']
    cols=[GRAY,PLUM,BLUE,TEAL,ORANGE]
    def byrule(f,ylabel,values,labels,cols,title,freq=True):
        paired(f,*values,labels,cols,ylabel,ylabel,t1=(0,20,40,60,80,100) if freq else (0,13,26,39,52,65),
            t2=(0,20,40,60,80,100) if freq else (0,13,26,39,52,65),u1='%' if freq else '次',u2='%' if freq else '次',
            region1='A　同镇的例外有相同偏移',region2='B　在每个职业内轮换例外答案',title=title)
    f=Fig('不告诉模型哪些是例外，哪种分法能少练几次？','例外和旧题连续三次都对才算通过  ·  每点是一个世界的 42 条例外，左右为同一批世界','图 22  /  P3',657)
    byrule(f,'等待（次）',across(worlds,'wait',sets),labels,cols,'第 2 层 O 的更新分配（越低越好）',False)
    f.foot('共享步长 0.22。同职分开指同职业各镇不共用分支。换方向仍按镇，改用随机方向。上限 64 次，未过记 65。')
    f.save(folder/'figures','22_prefix')
    stats=fetch(folder,'prefix_tests')
    rows=[]
    for name,tag,c in [('H40','共享 − 按镇',TEAL),('H41','随机 − 同职分开',BLUE),('H42','同职分开 − 按镇',PLUM),('H43','随机向 − 能量向',ORANGE)]:
        for index,short in enumerate(['原','换']):
            z=stats[(stats['name']==name)&(stats.rule==rules[index])].iloc[0]
            v=take(index,z.reference)-take(index,z.test)
            assert abs(v.mean()-z['mean'])<1.e-6 and np.allclose(intervals(v,121640,8),[z.low,z.high])
            rows.append((short+' · '+tag,v,c,(z.low,z.high)))
    f=Fig('同样的 42 条例外，等待差能跨规则重现吗？','每个点是同一世界里的等待差  ·  正值表示减号后面的方法更快  ·  两种规则各四项主比较','图 23  /  P3',800)
    ticks=limits(rows,10)
    forest(f,rows,ticks,'每条例外少练的次数（次）','规则与比较',digits=1,unit='次',left=238,right=842,top=156,step=61,uncertainty='99.375% 描述区间')
    f.foot('原为原规则，换为交换规则。随机向和能量向均按镇分。每组 12 个世界。还需核对训练结束时的质量。')
    f.save(folder/'figures','23_prefix_tests')
    other=['D22','D28','D34','Col','C1','C01','F1','F01']
    lab=['0.22','0.28','0.34','分开','C1','C0.1','F1','F0.1']
    palette=[GRAY,GRAY,GRAY,TEAL,BLUE,BLUE,ORANGE,ORANGE]
    f=Fig('增大学习率或让模型自己分配，能追上同职业分开吗？','前三组只改共享步长。C 用上下文，F 用已给出的镇与职业。数字为路由器相对步长','图 24  /  P3',683)
    byrule(f,'等待（次）',across(worlds,'wait',other),lab,palette,'纯共享、按镇、学习路由（越低越好）',False)
    f.foot('每个世界 42 条例外。未通过记 65。学习路由在物品前选两组，只试两档步长。早达标还要看结束能否保持。')
    f.save(folder/'figures','24_learned')
    for keys,labs,colors,num,title,filename in [
        (sets,labels,cols,37,'分组之后，训练结束还能同时答对新旧题吗？','s37_prefix_last'),
        (other,lab,palette,38,'共享步长和学习路由会改变最终稳定率吗？','s38_router_last')]:
        f=Fig(title,'末三轮联合通过率  ·  每条例外和该职业全部常规题必须连续三轮都答对  ·  12 个世界等权','补图 '+str(num)+'  /  P3',657)
        byrule(f,'稳定率（%）',across(worlds,'stable',keys,100),labs,colors,'第 2 层 O 的更新分配（越高越好）')
        f.foot('左图原规则，右图仅轮换例外答案。每点是一个世界的 42 条例外。按职业置换与随机等分各取三次均值。' if num==37 else
               '前三个数为共享步长。分开为同职业分开。C 读上下文，F 读镇和职业。1 和 0.1 表示路由器步长相对主步长的倍数。')
        f.save(folder/'figures',filename)
    router=other[4:]
    f=Fig('训练到最后，学习路由还在使用最初选的组吗？','在同一份留出句上比较训练前后排名首位的组  ·  各组 192 个镇和职业的条件','补图 39  /  P3',665)
    byrule(f,'首选组更换率（%）',across(gates,'top1_switch',router,100),['C1','C0.1','F1','F0.1'],palette[4:],
        '学习路由的输入与相对步长（C 读上下文，F 读镇和职业）')
    f.foot('每个点是一个世界。选中两个分支时只看第一名。C 的输入也随训练改变。首选不变时，权重仍可能改变。')
    f.save(folder/'figures','s39_router')
    ab=fetch(folder,'prefix_ablation')
    rows=[]
    for ru,rname in zip(rules,['原','换']):
        for ar,l,c in [('Town','按镇',TEAL),('TownRandom','随机方向',ORANGE)]:
            u=ab[(ab.rule==ru)&(ab.arm==ar)].pivot(index='world',columns='kind',values='rare')*100
            for k,label in [('normal','原样'),('off','关闭'),('shift','错组')]:
                rows.append((rname+' · '+l+' · '+label,u[k],c if k=='normal' else GRAY))
    f=Fig('预测时关掉分支或换错组，训练结果还在吗？','末次检查  ·  前缀和权重都固定。关闭时只走共享主干，错组时把目标分组编号加一后循环','补图 40  /  P3',876)
    grid(f,rows,'独立世界（2026123101 至 2026123112）','例外正确率（%）',digits=0,left=244,step=46,split=(3,6,9))
    f.foot('原为原规则，换为交换规则。每格 42 条例外。干预改变模型工作状态，不能把差直接当作分支所存知识。')
    f.save(folder/'figures','s40_call')
    keys=['D22','Town','Half','Col','Rand','Stack']
    names=['共享','按镇','一半','同职分开','随机分','集中']
    f=Fig('要求持续到结束时，分配方式还有影响吗？','找到最后一次出错后的连续三次通过  ·  例外和同职业常规必须同时正确  ·  未通过记 65','补图 41  /  P3',649)
    byrule(f,'持续等待（次）',across(worlds,'through',keys),names,[GRAY,TEAL,PLUM,BLUE,ORANGE,GRAY],
        '更新分配方式（越低越好）',False)
    f.foot('一半指按镇分配一半更新，其余留给共享 O。集中按职业成块填入 12 组。数字为每组 12 个世界的均值。')
    f.save(folder/'figures','s41_wait')

def equal_charts(folder):
    x=fetch(folder,'equal_worlds')
    q=x.set_index(['rule','arm','world']).sort_index()
    keys=['E','Random','Input','Match','Match2','Other'];labs=['高响应','随机','换入','等量','等量二','换出']
    colors=[TEAL,GRAY,ORANGE,BLUE,PLUM,GRAY]
    for fkey,k,title,unit,up,stem,axes,small in [
      ('source',42,'只换输入方向，当前这句话的改动会相差多少？','源句收益（毫 nat）','在同一预热状态，模拟一次例外更新  ·  只改变本镇分支  ·  看原句正确词损失的下降','s42_train','源句损失下降越多越好','换入只改输入方向，换出只改输出方向。等量和等量二逐句匹配高响应的写入变化。横线和上方标注为均值。'),
      ('held',43,'把原句上的写入调到相等，留出措辞还会受益吗？','复述收益（毫 nat）','同一个镇和职业，换用第四种措辞  ·  比较物品词的损失下降  ·  重点看高响应与等量','s43_held','留出句损失下降越多越好','每点一个世界，42 条源句各自从相同预热模型出发。等量二使用另一套输入方向。随机与高响应的维数相同。'),
      ('old_abs',44,'原句写入相等时，同镇的常规答案受多少影响？','旧题变化（毫 nat）','只改本镇分支  ·  逐题取正确物品词损失变化的绝对值，再对同镇常规题取平均','s44_old','绝对变化越小，波及越少','每点为一个世界的 42 条例外。绝对变化不区分帮助和伤害，也不能直接等同于答错。两张图的纵轴范围相同。')]:
        pairs=[[q.loc[(r,key)][fkey] for key in keys] for r in ['Native','Rotated']]
        peak=max(y.max() for a in pairs for y in a)
        floor=min(0,min(y.min() for a in pairs for y in a))
        delta=10**math.floor(math.log10((peak-floor)/5))
        step=next(t*delta for t in [1,1.5,2,2.5,3,4,5,6,8,10] if t*delta>=(peak-floor)/6)
        ticks=bracket([math.floor(floor/step)*step,math.ceil(peak/step)*step],step)
        dd=1 if step>=1 else (2 if step>=.1 else 3)
        f=Fig(title,up,'补图 '+str(k)+'  /  P3',672)
        paired(f,*pairs,labs,colors,unit,unit,t1=ticks,t2=ticks,u1='毫 nat',u2='毫 nat',digits1=dd,digits2=dd,
            region1='A　同镇例外共享一条规律',region2='B　职业内部轮换例外答案',title='选择输入、输出方向与匹配方式（'+axes+'）')
        f.foot(small)
        f.save(folder/'figures',stem)

def early_late(folder):
    r=fetch(folder,'shared_shared')
    s=r[(r.arm=='Rec')&(r.field=='joint')].set_index(['loop','kind','world']).sort_index()
    f=Fig('同样借来两项改动，哪一轮之后还能换对答案？','只限记录首轮看条件  ·  在问题末词同时改变分部与物品  ·  第四格是另一分部、另一物品的口令','图 26  /  P1',652)
    def rates(t):return [100*s.loc[t,k].answer for k in ['original','random','delta','direct']]
    paired(f,rates(1),rates(3),['原样','随机','两项相加','直接移入'],[GRAY,ORANGE,TEAL,BLUE],
        '第四格命中率（%）','第四格命中率（%）',t1=(0,20,40,60,80,100),u1='%',digits1=2,digits2=2,
        region1='A　第一轮后改，继续算三轮',region2='B　第三轮后改，继续算一轮',
        title='问题末词的改法（两项变化来自常规题，直接移入用本表新问题的完整状态）')
    f.foot('每个点为一个世界的 1,024 问，随机项为 16 次等长改动的均值。上方为 12 个世界等权均值。')
    f.save(folder/'figures','26_transfer_time')

def prefix_audit(folder):
    d=fetch(folder,'prefix_worlds').set_index(['rule','arm','world']).sort_index()
    f=Fig('同一职业的不同镇各用一组，例外学得更快吗？','不标注例外  ·  192 个条件等分 12 组  ·  每组 16 个条件，只改变成员构成  ·  两图各点都是世界均值','图 27  /  P3',664)
    groups=[(r,k) for r in ['Native','Rotated'] for k in ['Rand','Col']]
    paired(f,[d.loc[key].wait for key in groups],[100*d.loc[key].stable for key in groups],
         ['原 · 随机','原 · 分开','换 · 随机','换 · 分开'],[GRAY,TEAL,GRAY,TEAL],
         title='原为原规则，换为职业内部轮换例外答案（分开时每组每种职业仅出现一次）')
    f.foot('各自先平均三套分法。12 个世界各 42 条例外。每条例外和同职业常规连续三轮答对才算过。未过记 65 次。')
    f.save(folder/'figures','27_group')
    s=fetch(folder,'position8_contributions')
    pos=s[(s.epoch==64)&(s.form==3)&(s.rule=='Rotated')]
    f=Fig('换过答案后，整句的损失差来自哪个词？','留出句中的 enters 和 collects 没有一起练过  ·  位置 10 是 collects，位置 12 是物品  ·  相对共享步长 0.22','图 28  /  P3',720)
    v0=['Town','Col']
    labels=['按镇','同职分开']
    f.text(37,134,'A　对每词平均损失差的贡献',20,INK,weight=620)
    f.text(654,134,'B　整句差分布',20,INK,weight=620)
    f.line(616,115,616,603,GRID,1.5)
    for j,(name,lab,col) in enumerate(zip(v0,labels,[TEAL,BLUE])):
        x=338+120*j;f.rect(x,118,16,16,col,1,1);f.text(x+23,133,lab,17,DARK)
    f.text(1060,134,'正值较差',17,ORANGE,'end')
    sy=vaxis(f,116,575,195,544,[-.01,0,.01,.02,.03,.04,.05],'贡献（nat / 词）')
    for i in range(1,15):
        x=116+(i-.5)*(575-116)/14
        f.text(x,573,i,17,DARK,'middle')
        for j,(name,lab,col) in enumerate(zip(v0,labels,[TEAL,BLUE])):
            values=pos[(pos.arm==name)&(pos.position==i)].set_index('world').contribution
            for w,u in values.items():f.add('词位',i,lab,w,u,'nat / 词')
            v=values.mean();x1=x-12+j*13
            f.rect(x1,min(sy(v),sy(0)),11,abs(sy(v)-sy(0)),col)
    f.text(349,615,'目标词位置（1 至 14）',19,INK,'middle',580)
    f.text(427,236,'动词',17,INK,'middle')
    f.text(493,466,'物品',17,INK,'middle')
    cats=[d.loc['Rotated',x].overall-d.loc['Rotated','D22'].overall for x in v0]
    distribution(f,cats,labels,[TEAL,BLUE],list(cats[0].index),'损失差（nat / 词）','',ticks=[-.1,0,.1,.2,.3,.4,.5],
        digits=4,area=(743,1090,195,544),panel='整句差',unit='nat / 词',legend=False,meanbelow=True)
    f.text(916,615,'更新分配',19,INK,'middle',580)
    f.foot('左图按 12 个世界等权。右图每个点为一个世界，横线与顶部数值给出均值。整句允许多 0.01 nat / 词。')
    f.save(folder/'figures','28_loss')
    c=fetch(folder,'prefix_curves')
    one=c[(c.world==2026123105)&(c.rule=='Rotated')]
    x=[one[one.arm==k].pivot(index='world',columns='epoch',values='overall') for k in ['D22','Town']]
    f=Fig('哪个时点开始，两个模型的整句损失拉开了？','交换规则  ·  事后追查最终差距最大的世界 2026123105  ·  每次评估都是同样的 192 句留出措辞','补图 45  /  P3',636)
    curves(f,x,list(range(1,65)),['共享 · 步长 0.22','按镇 · 步长 0.22'],[GRAY,TEAL],['circle','square'],
        '每词损失（nat）','每条例外已曝光次数（次）',np.arange(.4,1.21,.1),xticks=[1,8,16,24,32,40,48,56,64],
        area=(105,1080,161,475),unit='nat / 词')
    f.foot('常规句和例外句分别占 97.5% 和 2.5%。此世界为定位越界而选。所有 12 个世界仍保留在最终比较中。')
    f.save(folder/'figures','s45_jump')
    a=fetch(folder,'position8_assignments')
    f=Fig('把三次分组分开比较，平均优势靠某一次抽签吗？','同职业强制分开与随机等分各三份，交叉比较九次  ·  计数单位始终为世界，九次差不独立','补图 46  /  P3',649)
    rows=[]
    for rule,tag,color in [('Native','原规则',BLUE),('Rotated','交换规则',TEAL)]:
        aa=a[a.rule==rule]
        for stat,label in [('min','最小值'),('mean','均值'),('max','最大值')]:
            v=aa.groupby('world').saved.agg(stat)
            rows.append((tag+' · '+label,v,color))
    ticks=limits(rows,5)
    forest(f,[forest_row(k,v,c,121641,1) for k,v,c in rows],ticks,'随机等待减分开等待（次）','世界内的九个差',unit='次',digits=1,uncertainty='95% 描述区间',left=220,top=155,right=837,step=57)
    f.foot('每个点给一个世界内的最小值、均值或最大值。小于 0 表示存在随机分组更快。主比较只用均值。')
    f.save(folder/'figures','s46_seeds')
    x=fetch(folder,'prefix_gates')
    x['arm']=x.arm.str.replace(r'^(Rand|Col)[123]$',r'\1',regex=True)
    q=x.groupby(['rule','arm','world']).mean(numeric_only=True)
    f=Fig('分组容量相近，调用次数和共同更新的机会也相近吗？','交换规则  ·  固定组按每个例外实际分配计算，学习路由按最后一次留出问句的两个权重计算','补图 47  /  P3',667)
    names=['Col','Town','Rand','Stack','C1','F1']
    slices=[q.loc['Rotated',k] for k in names]
    paired(f,[u.effective for u in slices],[u.dot_rare for u in slices],
        ['分开','按镇','随机','集中','C1','F1'],[TEAL,BLUE,GRAY,ORANGE,PLUM,BLUE],
        '有效组数（组）','重合权重之和',t1=[0,2,4,6,8,10,12],t2=[0,10,20,30,40,50,60,70],u1='组',u2='权重和',
        region1='A　整个训练期负载均匀吗？',region2='B　同职业例外共用多少分支？',title='分配方法（C1 读上下文，F1 读职业和镇名）')
    f.foot('左图为组调用份额平方和的倒数。右图在所有同职业例外对上累加对应组权重乘积。每点一个世界。')
    f.save(folder/'figures','s47_load')

def neighbor_charts(folder):
    z=fetch(folder,'neighbors_worlds')
    v=z.set_index(['rule','kind','world']).sort_index()
    conditions=[(r,k) for k in ['old','rare'] for r in ['Native','Rotated']]
    rows=[]
    for (r,k),lab,c in zip(conditions,['原 · 仅常规','换 · 仅常规','原 · 仅例外','换 · 仅例外'],[ORANGE,ORANGE,TEAL,TEAL]):
        t=v.loc[(r,k)].delay
        rows.append((lab,t,c,intervals(t,121653,1)))
    f=Fig('换组以后，同一道例外什么时候学得更慢？','同一职业  ·  只用随机分组  ·  相对同组中没有其他同职业成员时的等待  ·  每个点是一个独立世界','图 29  /  P3',601)
    forest(f,rows,limits(rows,5),'同组后多等的次数（次，正值为延迟）','规则与成员',unit='次',digits=2,
            uncertainty='95% 描述区间',left=211,right=830,top=162,step=70)
    f.foot('原、换指两种规则。仅常规有 309 条可比题，仅例外有 82 条。题集不同。换组还会改变其余职业，属于事后复核。')
    f.save(folder/'figures','29_neighbors')
    f=Fig('有同职业的其他成员，学完后还能连续答对吗？','相同目标在三次抽签里既单独出现过，也有同职业成员作伴  ·  只比较末三轮能否都答对','补图 48  /  P3',669)
    paired(f,*[[100*v.loc[(r,k)][m] for r in ['Native','Rotated'] for m in ['stable_clean','stable']] for k in ['old','rare']],
        ['原 · 无','原 · 有','换 · 无','换 · 有'],[GRAY,ORANGE,GRAY,ORANGE],'末三轮稳定率（%）','末三轮稳定率（%）',
        t1=(0,20,40,60,80,100),t2=(0,20,40,60,80,100),u1='%',u2='%',region1='A　有无同职业常规 · 309 条',
        region2='B　有无同职业例外 · 82 条',title='原、换指两种规则。各图中另一个类别始终不在同组。')
    f.foot('每个世界先平均题目，同题同状态多次时先求均值。两个题集有交集。分配改变了其他组员，不能断言是哪一句造成差异。')
    f.save(folder/'figures','s48_neigh_last')

def write_charts(folder):
    d=fetch(folder,'write_worlds').set_index(['rule','policy','world']).sort_index()
    a=fetch(folder,'write_affected').set_index(['rule','policy','world']).sort_index()
    w=fetch(folder,'write_tests')
    ranks=['Native','Rotated']
    compare=[(r,m) for r in ranks for m in ['Other','Hit']]
    f=Fig('同一批、同一组，停掉哪种旧句的写入？','先固定全部组员  ·  同一批里各停相同数量的分支更新  ·  只看同组中有同职业旧句、没有同职业其他例外的题','图 30  /  P3',672)
    paired(f,[a.loc[k].wait for k in compare],[a.loc[k].stable*100 for k in compare],
           ['原 · 其他','原 · 同职','换 · 其他','换 · 同职'],[GRAY,TEAL,GRAY,TEAL],
           title='原、换是两版规则。其他、同职指这一组停止写入的旧句种类。')
    f.foot('每点一个世界。每世界先平均符合条件的题和分组。只停第二层输出修正的梯度，其余参数仍学习。')
    f.save(folder/'figures','30_matched')
    labs=['随机','已见停','九成停','分开','分且停']
    pol=['Rand','Warm','Prob','Col','ColWarm']
    colors=[GRAY,ORANGE,PLUM,TEAL,BLUE]
    def sides(frame,keys,metric,fac=1):
        return [[fac*frame.loc[(r,k)][metric] for k in keys] for r in ranks]
    for uid,stem,metric,name,text,axis,foot in [
        ('图 31','31_stop','wait','平均等待（次）','只靠模型当前的把握，能选对哪些写入该停吗？','已见停按预热出现过的条件，九成停按当前正确物品的概率。',
         '随机分组下前三项只改写入。分开指同职业各镇分开，分且停再把预热见过的条件停写。未达标记 65。'),
        ('补图 49','s49_stop_last','stable','末三轮稳定率（%）','这些训练规则能让模型到最后还答对吗？','连续三次必须同时答对新题和同职业的全部常规题。',
         '后三种依次为正确物品概率 ≥ 90% 时停写、同职业分开、分开后再让已见条件停写。每点一个世界。')]:
        isw=metric=='wait'
        f=Fig(text,'12 个新世界  ·  每世界 42 个例外，各有三套分组。'+axis,uid+'  /  P3',694)
        ticks=[0,13,26,39,52,65] if isw else [0,20,40,60,80,100]
        unit='次' if isw else '%'
        paired(f,*sides(d,pol,metric,1 if isw else 100),labs,colors,name,name,t1=ticks,t2=ticks,u1=unit,u2=unit,
                region1='A　原规则',region2='B　同职业内交换例外答案',title='写入规则（分支前向始终开启）')
        f.foot(foot);f.save(folder/'figures',stem)
    rows=[]
    for h,tag,ref,hyp,c in [('H54','停其他 − 停同职','Other','Hit',TEAL),('H55','随机 − 已见停','Rand','Warm',ORANGE),
             ('H56','随机 − 九成停','Rand','Prob',PLUM),('H57','随机 − 同职分开','Rand','Col',BLUE),('H58','已见停收益之差','Rand','Warm',GRAY)]:
        for r,short in zip(ranks,['原','换']):
            z=w[(w.rule==r)&(w.name==h)].iloc[0]
            hh=(a if h=='H54' else d).loc[r]
            v=hh.loc[ref].wait-hh.loc[hyp].wait
            if h=='H58':v=v-hh.loc['Col'].wait+hh.loc['ColWarm'].wait
            assert np.isclose(v.mean(),z['mean']) and np.allclose(intervals(v,121654,10),[z.low,z.high])
            rows.append((short+' · '+tag,v,c,(z.low,z.high)))
    f=Fig('换了训练规则，哪些差能在两种任务里重现？','原、换指同一批世界的两套规则。末两行是随机分组比同职分开多得到的已见停收益。','图 32  /  P3',872)
    forest(f,rows,limits(rows,10),'平均少等的次数（次）','规则和比较',digits=1,unit='次',left=253,right=856,top=150,step=58,uncertainty='99.5% 描述区间')
    f.foot('前两行只计受影响的题，其余每个世界计全部 42 条。各项均有 12 个世界。方向支持还需检查旧题和整句。')
    f.save(folder/'figures','32_stop_diffs')
    u=fetch(folder,'write_dose').groupby(['kind','rule','policy','world']).rate.mean()
    ix=[(ru,k) for ru in ranks for k in ['Hit','Warm','Prob']]
    f=Fig('常规句和例外句各有多少次没有写进分支？','实际训练中的每条句子计一次  ·  同一世界先平均三张分配表  ·  全部随机等分  ·  只停物品前位置的分支梯度','补图 50  /  P3',670)
    paired(f,*[[100*u.loc[(part,r,m)] for r,m in ix] for part in ['old','rare']],
          ['原·配对','已见','九成','换·配对','已见','九成'],[BLUE,ORANGE,PLUM]*2,
          '停止写入的比例（%）','停止写入的比例（%）',t1=(0,20,40,60,80,100),t2=(0,20,40,60,80,100),
          u1='%',u2='%',region1='A　常规句 · 每臂 104,832 次',region2='B　例外句 · 每臂 2,688 次',
          title='前 3 项原规则，后 3 项轮换。配对为停同职，另两项按预热已见和正确概率九成。')
    f.foot('配对中停同职业与停其他的数量完全相等。概率来自算完前向后的实际物品词。没有改变下一词预测的损失。')
    f.save(folder/'figures','s50_stop_rates')
    f=Fig('改变写入或分组，最后的常规题付出多少代价？','对随机等分的末次差  ·  两版规则均用同一组初始模型  ·  两图正值都表示质量下降','补图 51  /  P3',692)
    ks=[(r,k) for r in ranks for k in ['Warm','Prob','Col']]
    def dif(field,fac):
        return [fac*(d.loc[(r,k)][field]-d.loc[(r,'Rand')][field]) for r,k in ks]
    x=dif('old',-100);y=dif('old_ce',1)
    def nice(data,minimum):
        lo=min([0]+[s.min() for s in data]);hi=max([minimum]+[s.max() for s in data])
        unit=10**math.floor(math.log10((hi-lo)/5))
        step=next(t*unit for t in [1,1.5,2,2.5,3,4,5,6,8,10] if t*unit>=(hi-lo)/6)
        return np.round(bracket([math.floor(lo/step)*step,math.ceil(hi/step)*step],step),10)
    paired(f,x,y,['原·已见','九成','分开','换·已见','九成','分开'],[ORANGE,PLUM,TEAL]*2,
           '常规正确率降幅（百分点）','常规物品词损失增量（nat）',t1=nice(x,1),t2=nice(y,.01),u1='百分点',u2='nat',
            digits1=2,digits2=3,region1='A　旧题下降上限 1 个百分点',region2='B　旧题物品词上限 0.01 nat',
            title='已见与九成为随机组停写。分开为同职业分组且全程写入。前 3 项原规则，后 3 项轮换。')
    f.foot('上限针对 12 个世界的平均差。还须核对整句损失、末次例外首选和末三轮稳定率。')
    f.save(folder/'figures','s51_stop_price')

def decision_chart(folder):
    d=fetch(folder,'write_worlds').set_index(['rule','policy','world']).sort_index()
    speed=[];loss=[]
    for rule in ['Native','Rotated']:
        for policy in ['Warm','Col']:
            r=d.loc[(rule,'Rand')];m=d.loc[(rule,policy)]
            speed.append(r.wait-m.wait);loss.append(m.old_ce-r.old_ce)
    f=Fig('同职业分开或让旧题停写，哪种做法能让例外少练几次？','相对随机等分的同世界差  ·  12 个世界，每个 42 道例外  ·  空心点代表世界，短横线和上方数字给均值','图 40  /  P3',685)
    paired(f,speed,loss,['原 · 停写','原 · 分开','换 · 停写','换 · 分开'],[ORANGE,TEAL]*2,
           '学会例外少等的次数（次）','常规物品损失增量（nat / 词）',
           t1=[-12,-6,0,6,12,18,24],t2=[-.05,0,.05,.1,.15,.2,.25],u1='次',u2='nat',
           digits1=2,digits2=4,region1='A　少练几次？正值表示更快',region2='B　末轮旧题 · 均值上限为 +0.0100',
           title='原、换为原规则和交换版。停写仅阻断旧题的分支更新，分开让同一职业的各镇使用不同分支。')
    y=(f.h-160)-.06/.30*((f.h-160)-194)
    f.line(657,y,1094,y,ORANGE,1.7,'6 5')
    f.text(960,259,'世界 09',17.5,MUTED,'end',600)
    f.line(967,253,1025,221,BASE,1.5)
    f.foot('新题与同职业旧题连续三轮全对，记第三轮，未达标记 65。右图虚线是均值限额。保留异常世界。')
    f.save(folder/'figures','40_tradeoff')

def health_charts(folder):
    orig=fetch(folder,'write_curve')
    w=2027010109
    a=orig[(orig.world==w)&(orig.rule=='Rotated')&(orig.arm=='Col1')].sort_values('epoch')
    v=fetch(folder,'health_epochs')
    v=v[(v.world==w)&(v.rule=='Rotated')&(v.arm=='Col1')].sort_values('epoch')
    assert len(a)==len(v)==64
    x=np.arange(1,65)
    traces=[pd.DataFrame([y.to_numpy()*100],index=[w]) for y in [v.old_n/150,v.rare_n/42,a.passed]]
    f=Fig('只看第一次学会，会错过哪一次退化？','世界 2027010109  ·  交换规则  ·  同职业各镇分开，第一种分配  ·  竖线是第 46 轮','图 36  /  P3',657)
    curves(f,traces,x,['常规题答对','例外题答对','例外曾经连续过关'],[TEAL,ORANGE,BLUE],['circle','square','diamond'],
           '答对或曾经过关的比例（%）','每条例外已练过的次数（次）',[0,20,40,60,80,100],
            xticks=[1,8,16,24,32,40,46,52,58,64],highlight=[46],endlabels=True)
    f.foot('常规 150 题，例外 42 题。过关要和同职业旧题连续三轮全对。第 46 轮新旧题均全错，仍有 33 题曾经过关。')
    f.save(folder/'figures','36_failure')
    z=fetch(folder,'health_worlds')
    counts=z.groupby(['world','policy']).size()
    assert ((counts==6)|(counts==2)).all()
    def rate(arms):
        zz=z[z.policy.isin(arms)]
        return 100*zz.worst.lt(75).groupby(zz.world).mean()
    rows=[(name,rate([pol]),col) for pol,name,col in [('D22','完全共享',GRAY),('Rand','随机等分',BLUE),
          ('Hit','随机 · 停同职',ORANGE),('Other','随机 · 停其他',ORANGE),('Full','随机 · 停全部同职',ORANGE),
          ('Warm','随机 · 停预热已见',ORANGE),('Prob','随机 · 九成停',ORANGE),('Col','同职分开',TEAL),
          ('ColWarm','分开 · 停预热已见',TEAL),('ColProb','分开 · 九成停',TEAL)]]
    f=Fig('旧题正确率曾跌破一半的训练集中在哪里？','每格给出该世界内的轨迹占比。共享每格 2 条，其他每格 6 条。检测留出措辞的 150 道旧题。','补图 54  /  P3',825)
    grid(f,rows,'独立世界（2027010101 至 2027010112）','训练方式 / 占比（%）',step=52,split=(1,7),left=249)
    f.foot('64 轮任意一轮末低于一半就计入。两版和多张表共用同一个初始化。不能把 672 条当作独立重复。')
    f.save(folder/'figures','s54_health')
    rr=fetch(folder,'health_replays')
    bad=z[z['last']<135].sort_values('world')
    assert len(bad)==3
    rr=rr[rr.form==3].merge(bad[['world','rule','arm']],on=['world','rule','arm']).sort_values(['world','epoch'])
    f=Fig('终点仍答错很多旧题，关掉分支能恢复吗？','按终点正确率低于九成选出三例  ·  两个时点都用留出的同一批旧题，各 150 道  ·  权重冻结','补图 55  /  P3',650)
    left,right,top,bottom=110,1060,170,501
    sy=vaxis(f,left,right,top,bottom,[0,30,60,90,120,150],'答对的常规题（道）')
    width=(right-left)/3
    for k,(lab,col) in enumerate([('保留分支',TEAL),('关闭分支',ORANGE)]):
        f.rect(112+225*k,111,23,17,col)
        f.text(149+225*k,127,lab,19,INK,weight=550)
    for j,(item,name) in enumerate(zip(bad.itertuples(),['01 · 停同职','09 · 同职分开','11 · 九成停'])):
        if j:f.line(left+j*width,top-18,left+j*width,bottom+65,GRID)
        f.text(left+(j+.5)*width,bottom+63,name,20,INK,'middle',550)
        for t,tick in enumerate([32,64]):
            entry=rr[(rr.world==item.world)&(rr.epoch==tick)].iloc[0]
            x=left+(j+.25+.5*t)*width
            f.text(x,bottom+28,f'第 {tick} 轮',17,MUTED,'middle')
            for b,(tag,lab,col) in enumerate([('old','保留',TEAL),('old_off','关闭',ORANGE)]):
                val=entry[tag];xp=x+(b-.5)*49
                f.rect(xp-20,sy(val),40,bottom-sy(val),col)
                f.text(xp,sy(val)-9,str(int(val)),19,col,'middle',650)
                f.add(item.rule,item.arm+' · '+str(tick),lab,item.world,val,'道')
    f.line(left,bottom,right,bottom)
    f.foot('横轴按世界末两位和训练轮次分组。01、11 是原规则，09 为轮换。这里只改变推理时的分支输出。')
    f.save(folder/'figures','s55_disable')

def jump_charts(folder):
    d=fetch(folder,'step_mix')
    s=fetch(folder,'step_tokens')
    names=['01 · 第 26 轮','09 · 第 46 轮','11 · 第 1 轮','12 · 第 1 轮']
    def panel(f,lines,label,ticks,unit,rate=False):
        bottom=f.h-151
        sy=vaxis(f,105,1083,188,bottom,ticks,label)
        step=978/4
        for j,(name,values,color) in enumerate(lines):
            width=978/len(lines);x=100+width*j
            f.rect(x,113,23,17,color)
            f.text(x+35,128,name,19,INK,weight=600)
            assert len(values)==4 and list(values.index)==[2027010101,2027010109,2027010111,2027010112]
            for i,(w,val) in enumerate(values.items()):
                f.add('counterfactual',names[i],name,w,val,unit)
                assert ticks[0]<=val<=ticks[-1]
                cx=105+step*(i+.5)+(j-(len(lines)-1)*.5)*(194/len(lines))
                ww=135/len(lines)
                f.rect(cx-ww/2,min(sy(val),sy(0)),ww,abs(sy(val)-sy(0)),color)
                if abs(sy(val)-sy(0))<1.5:f.line(cx-ww/2,sy(val),cx+ww/2,sy(val),color,2)
                z=f'{val:.0f}' if rate else ('≈0' if abs(val)<.005 else f'{val:.2f}'.replace('-','−'))
                f.text(cx,sy(max(0,val))-9,z,17.5,color,'middle',650)
        for i,name in enumerate(names):
            if i:f.line(105+i*step,172,105+i*step,bottom,GRID)
            f.text(105+step*(i+.5),bottom+32,name,19,INK,'middle',550)
        f.text(594,bottom+70,'案例（世界末两位和首次轮末跌破五成的轮次）',19,INK,'middle',550)
    def find(j,key='change'):
        a=d[d['mask']==j]
        return a.set_index('world')[key].sort_index()
    def use(k):return s[s.source==k].set_index('world').change.sort_index()
    f=Fig('旧题损失突升，这一步是哪部分参数改变了答案？','四条已知异常  ·  每例定位到旧题损失上升最多的一步  ·  单独施加该步的实际参数变化','图 37  /  P3',660)
    panel(f,[('只改条件分支',find(1),TEAL),('只改共享参数',find(14),ORANGE),('全部更新',find(15),BLUE)],
        '旧题物品损失增加（nat / 词）',[-1,0,2,4,6,8,10,12],'nat')
    f.foot('均为 150 道旧题的平均增量。≈0 表示绝对值小于 0.005。只解释已选出的一步，不能说明更早的原因。')
    f.save(folder/'figures','37_step')
    f=Fig('只让某些词的损失改变共享参数，旧题还能答对吗？','预测物品是第 12 个位置。只开物品、只开其余 13 处、全部 14 处，步长与原批量相同。','图 38  /  P3',655)
    panel(f,[('只用物品词',use('object'),TEAL),('只用其余 13 个词',use('other'),ORANGE),('用整句改共享参数',use('all'),BLUE)],
        '旧题物品损失增加（nat / 词）',[-1,0,2,4,6,8,10,12],'nat')
    f.foot('四例各有 150 道旧题。固定分支和更新前的预测。负值表示损失下降，≈0 表示绝对值小于 0.005。')
    f.save(folder/'figures','38_source')
    f=Fig('哪一个预测位置的梯度改变了物品答案？','第 46 轮的第 150 步  ·  世界 2027010109  ·  本批 13 句  ·  只改变共享参数，保留原分母和步长','图 39  /  P3',652)
    pos=np.arange(1,15)
    seq=s[s.world==2027010109].pivot(index='source',columns='position',values='old')
    ticks=['1','2','3','4','5','6','7','8','9','10','11','12','13','14']
    sy=vaxis(f,112,1070,178,469,[0,30,60,90,120,150],'答对的常规物品题（道）')
    for i,(mode,lab,c) in enumerate([('only','只用这一位置的梯度',TEAL),('omit','只去掉这一位置的梯度',ORANGE)]):
        x=111+362*i
        f.rect(x,113,25,16,c);f.text(x+36,128,lab,19,c,weight=600)
        for k in pos:
            x=112+(k-.5)*958/14
            v=seq.loc[mode,k]
            cx=x+(i-.5)*23
            f.add('答对',k,lab,2027010109,v,'道')
            f.rect(cx-10,sy(v),20,sy(0)-sy(v),c)
            if v==0:f.line(cx-9,sy(0)-1,cx+9,sy(0)-1,c,2)
            if k in (8,12):f.text(cx,sy(v)-8,str(int(v)),14.2 if v else 16,c,'middle',630)
            if i==1:f.text(x,502,k,17,INK,'middle')
    f.line(112,469,1070,469,BASE)
    f.text(594,551,'各词的预测位置（5 为职业，8 为 depot，12 为物品）',19,INK,'middle',550)
    f.foot('左柱只用该处，右柱移除该处。第 8 处突变。移除它仍然预测全部 14 个词，仅这一步不接收此处梯度。')
    f.save(folder/'figures','39_depot')
    f=Fig('有哪一组共享参数单独就能使旧题失准？','同一时点的三组实际参数变化  ·  两层的 QK，两个 V 和 O，其余含嵌入、归一化、前馈层及预测头','补图 56  /  P3',649)
    panel(f,[('只改共享 QK',find(2),TEAL),('只改共享 VO',find(4),ORANGE),('其余共享参数',find(8),BLUE)],
        '旧题物品损失增加（nat / 词）',[-1,0,2,4,6,8,10,12],'nat')
    f.foot('只施加一组时其余各组固定，条件修正也固定。三组的损失变化通常不可相加。≈0 为绝对值小于 0.005。')
    f.save(folder/'figures','s56_modules')
    f=Fig('缩小当步的全部变化，能避开这次失准吗？','四例各 150 道旧物品题  ·  只缩小这一步，之前的所有参数更新不变  ·  对照的是当步答对数','补图 57  /  P3',645)
    panel(f,[(lab,find(k,'old'),c) for lab,k,c in [('更新前',0,GRAY),('原步长',15,ORANGE),('一半',16,BLUE),('四分之一',17,TEAL)]],
          '答对的常规物品题（道）',[0,30,60,90,120,150],'道',True)
    f.foot('第 01 例即使用四分之一步也没有答对。另三个案例有局部缓解。此处不比较继续训练后的学习速度。')
    f.save(folder/'figures','s57_half')

def phase_change(folder):
    t=fetch(folder,'scope_checks').set_index('world').sort_index()
    p=round_data(folder,'scope_paths')
    q=50*(p('branch')+p('item'));k=50*(p('code_branch')+p('code_item'))
    q=q/100;k=k/100
    rows=[('原题正确率',100*t.native,GRAY),
          ('问法改变 · 第一轮',q[1],BLUE),
          ('口令改变 · 第一轮',k[1],ORANGE),
          ('口令改变 · 第二轮',k[2],TEAL),
          ('口令改变 · 第三轮',k[3],PLUM),
          ('口令改变 · 第四轮',k[4],ORANGE),
          ('第二轮交叉 · 第四格',100*t.diagonal,TEAL)]
    f=Fig('答对同一类题，取口令也在同一轮吗？','第 01 和 03 列原题全对。分别观察第二、三轮单独收到新口令后，最终报告新词的比例。','图 33  /  P1',744)
    grid(f,rows,'模型所在世界（82401 至 82412）','改变位置 / 命中率（%）',step=58,split=(1,2,6),left=244)
    f.foot('每格 8,192 题。单轮替换只改问题末词看到的前文。交叉时从两张不同的表分别取 K 和 V，观察第四格。')
    f.save(folder/'figures','33_read_time')

def timing_charts(folder):
    u=fetch(folder,'timing_worlds')
    palette={'main':TEAL,'earlier':BLUE,'zero':PLUM}
    for k,batch,study,number,name in [('main','82401 至 82412','E15 每个低频组合练 256 次','图 34','34_pick'),
            ('earlier','82201 至 82212','E13 每个低频组合练 256 次','补图 52','s52_earlier'),
            ('zero','82401 至 82412','E15 训练中完全拿掉这些组合','补图 53','s53_zeropick')]:
        z=u[u.cohort==k];c=z[z.selected].set_index('world').sort_index()
        a=z.pivot(index='world',columns='round',values='diagonal').sort_index()
        rows=[('常规 · 第二轮',c.cal2*100,TEAL),('常规 · 第三轮',c.cal3*100,PLUM),
          ('低频 · 固定第二轮',a[2]*100,TEAL),('低频 · 固定第三轮',a[3]*100,PLUM),
          ('低频 · 按常规选择',c.diagonal*100,BLUE),('低频 · 单项参照',c.reference*100,GRAY),
          ('低频 · 同轴抵消',c.cancel*100,ORANGE)]
        f=Fig('用常规题选轮次，新低频题能拼出第四个答案吗？',study+'  ·  前两行是校准命中率。由较高的一行决定在哪一轮换入两种信息。',number+'  /  P1',767)
        grid(f,rows,'模型所在世界（'+batch+'）','操作 / 命中率（%）',step=60,split=(2,4,6),left=244)
        f.foot('每列用 3,072 问定一轮，再测 4,096 问。异轴要答第四格，同轴要答原词。单项参照取单 K、单 V 和原题中的最高值。')
        f.save(folder/'figures',name)
    rows=[]
    for label,pretty in [('fixed2','对固定第二轮'),('fixed3','对固定第三轮'),('opposite','对未选轮次'),('cross','对最好单项')]:
        for source,model in [('main','本批'),('earlier','前批')]:
            z=u[u.cohort==source]
            c=z[z.selected].set_index('world').sort_index();v=c.diagonal
            if label=='cross':d=c.cross
            elif label=='opposite':d=100*(v-z[~z.selected].set_index('world').diagonal)
            else:d=100*(v-z[z['round']==int(label[-1])].set_index('world').diagonal)
            rows.append((model+' · '+pretty,d,palette[source],intervals(d,121659,12)))
    f=Fig('选好轮次以后，第四格命中率提高多少？','新表检验  ·  本批 E15，前批 E13  ·  每点一个世界，横线为配对重抽的 99.58% 描述区间','图 35  /  P1',798)
    forest(f,rows,[-100,-75,-50,-25,0,25,50,75,100],'选中轮次相对各参照的改善（百分点）','模型与参照',digits=1,unit='百分点',left=222,right=820,top=159,step=61,uncertainty='99.58% 描述区间')
    f.foot('每个模型用常规题选一次。若选择本身是第二轮，相对固定第二轮的差恰为零。每组 12 个世界。')
    f.save(folder/'figures','35_pick_gain')

def selects(folder,entries=None):
    funcs={'decision':lambda:decision_chart(folder),'jumps':lambda:jump_charts(folder),'health':lambda:health_charts(folder),'phase':lambda:phase_change(folder),'timing':lambda:timing_charts(folder),'write':lambda:write_charts(folder),'neighbors':lambda:neighbor_charts(folder),'prefixaudit':lambda:prefix_audit(folder),'instant':lambda:early_late(folder),'equal':lambda:equal_charts(folder),'prefix':lambda:prefix_charts(folder),'scope':lambda:scope_charts(folder),'same':lambda:(mason(folder),same_read(folder),first_lasting(folder)),'unmarked':lambda:same_read(folder,True),'duration':lambda:marked_guard(folder),'local':lambda:(last_local(folder),reference_memory(folder)),'example':lambda:one_example(folder),'two':lambda:two_colors(folder),'ready':lambda:readiness(folder),'late':lambda:late_charts(folder),'syntax':lambda:syntax(folder),'position':lambda:position_paths(folder),'common':lambda:common_ops(folder),'isolated':lambda:isolated(folder),'joint':lambda:joint(folder),'first_paths':lambda:first_paths(folder),'crossed':lambda:structure(folder),'word':lambda:word_cost(folder),'horizon':lambda:horizon(folder),'guards':lambda:loss_guard(folder),'where':lambda:rare_worlds(folder),'p0':lambda:(condition(folder),condition(folder,True),learnability(folder),sides(folder)),
           'p1':lambda:(p1(folder),round_overview(folder)),
           'p2':lambda:p2(folder),'p3':lambda:(p3(folder),stricter(folder)),
           'transfer':lambda:transfer_panel(folder),
           'first':lambda:(first_read(folder),round_overview(folder,'bind')),
           'online':lambda:online(folder),'pair':lambda:dynamics(folder)}
    for key in (entries or funcs.keys()):
        funcs[key]();print('saved',key)
if __name__=='__main__':selects(Path(sys.argv[1]),sys.argv[2:])
