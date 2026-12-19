"""SS3 charts and the real-model baseline. Plots are generated from paired totals."""
import plotting as u
from plotting import Panel,rows,entry,single,forest,A,S,ROOT,paths,ink,ink2,muted,teal,brick,blue,rule
import csv,math,json,numpy as np
P='cap_cuv_5'
labels={'flat0':'平坦 · 无均衡','flat':'平坦 · 辅助均衡','flat@0.0015':'平坦 · 半步长','shared':'固定共享专家',
'residual':'条件残差 · 部分','all_residual':'条件残差 · 全部','nested':'分层硬门控','parallel_prob':'两路并行预测',
'serial_cap':'传递预测','unb_cuv_5':'平坦快更 · 无均衡','aux_cuv_5':'平坦快更 · 均衡','par_cuv_5':'并行 + 快更','mean_cuv_5':'平均预测 + 快更',
'cap_craw_5':'传递 + 普通快更',P:'传递 + 校正快更'}
def synth(h,formal):
    path=ROOT/'synthetic_structure/transfer'/('ss3_confirm' if formal else 'ss3_development')
    cells=rows(path/'summary.csv')
    table={(v['arm'],v['metric'],v['cell']):v for v in cells}
    tag='确认 24 个独立家庭' if formal else '开发 2 个家庭，横线仅为两次结果范围'
    def stat(m,k='change',c='c1n1',label=None):
        r=table[m,k,c];g=json.loads(r['per_family'])
        assert len(g)==(24 if formal else 2)
        assert abs(sum(g)/len(g)-float(r['estimate']))<1e-10
        l,r0=(r['lo'],r['hi']) if formal else (min(g),max(g))
        return entry(label or labels[m],r['estimate'],l,r0,100)
    n=963 if formal else 76
    foot=f'两项条件都成立  ·  {n} 个目标改写，各 32 次独立于训练的读数  ·  '+tag
    group=['flat0','flat','shared','residual','all_residual','nested','serial_cap','aux_cuv_5','par_cuv_5','mean_cuv_5',P]
    h['functional']=forest('functional','专家组织','未见改写正确率（%）',[0,20,40,60,80,100],[stat(m) for m in group],foot,True,2,True)
    h['switch']=forest('switch','复用变换 / 旧预测可用','未见改写正确率（%）',[0,20,40,60,80,100],[
        stat(P,'change',c,l) for c,l in [('c0n0','无共享，无旧预测'),('c0n1','无共享，有旧预测'),('c1n0','有共享，无旧预测'),('c1n1','有共享，有旧预测')]],
        f'四组同一批 {n} 个改写  ·  保持新题答案与曝光  ·  '+tag,True,2,True)
    h['retention']=forest('retention','复习旧题以后','已教新组合的正确率（%）',[0,20,40,60,80,100],[
        stat(m,'seen_review') for m in ['flat0','flat','flat@0.0015','nested','serial_cap','aux_cuv_5','par_cuv_5',P]],
        f'每世界 48 个目标组合，每个 32 次读数  ·  仅复习 8,192 个旧题  ·  '+tag,True,2,True)
    if formal:
        t=rows(path/'contrasts.csv')
        def diff(ref,cond,lab):
            p=single(t,ref=ref,arm=P,metric='change',cell=cond)
            return entry(lab,p['estimate'],p['lo'],p['hi'],100)
        h['joint']=forest('joint','变化量之差','未见改写正确率差（百分点）',[-20,0,20,40,60,80,100],[
            diff(m,c,l) for m,c,l in [('flat','C_by_N','交互 · 减平坦'),('par_cuv_5','C_by_N','交互 · 减并行快更'),
                ('mean_cuv_5','c1n1','两项全开 · 减平均'),('serial_cap','c1n1','两项全开 · 减无快更')]],
              '交互 = 两项全开 − 仅有共享 − 仅有旧预测 + 两项全关  ·  配对 24 个家庭，95% 区间',True,2)
    stages=['seen_x1','seen_x2','seen_x4','seen_x8','seen']
    g=Panel('learning',577,'各组合每次真实曝光后的正确率')
    g.txt(26,42,'已教新组合正确率（%）',24,ink,True)
    coord=lambda j,y:(101+146*j,431-y*3.47)
    for tick in range(0,101,20):
        x,y=coord(0,tick)
        g.line(x,y,694,y,rule if tick else ink2)
        g.txt(81,y+8,str(tick),22,ink2,False,'end')
    g.line(101,84,101,431,ink2)
    for i in range(5):
        x,y=coord(i,0);g.line(x,y,x,y+6,ink2)
        g.txt(x,466,str(2**i),22,ink2,False,'middle')
    g.txt(395,506,'每个已教组合的曝光数（次，按倍数递增）',22,ink,True,'middle')
    g.txt(743,55,'方法',21,muted)
    g.txt(1115,55,'五点均值',21,muted,True,'end')
    for i,(arm,col,kind) in enumerate([(P,teal,0),('mean_cuv_5','#6445a2',1),('par_cuv_5',blue,2),('flat',brick,1),('serial_cap','#526373',0)]):
        pts=[stat(arm,k) for k in stages];a=stat(arm,'seen_auc')
        assert abs(a[1]-np.mean([p[1] for p in pts]))<1e-8
        shp=-6+3*i
        coords=[]
        for j,(l,v,lo,hi) in enumerate(pts):
            x,y=coord(j,v);x+=shp;coords.append((x,y))
            g.line(x,coord(j,lo)[1],x,coord(j,hi)[1],col,2)
            for t in (lo,hi):g.line(x-4,coord(j,t)[1],x+4,coord(j,t)[1],col,2)
            u.OUT.append(dict(figure='learning',label=l+f' × {2**j}',estimate=v,lo=lo,hi=hi,axis='已教正确率 %'))
        for (x0,y0),(x1,y1) in zip(coords,coords[1:]):g.line(x0,y0,x1,y1,col,3.1,'8 6' if i in (1,3) else '')
        for x,y in coords:g.point(x,y,col,kind,6.4)
        cy=105+66*i
        g.point(749,cy-6,col,kind,7)
        g.txt(773,cy,a[0],22,ink)
        g.txt(1117,cy,f'{a[1]:.2f}%',23,col,True,'end')
        u.OUT.append(dict(figure='learning',label=a[0]+' 均值',estimate=a[1],lo=a[2],hi=a[3],axis='五点平均已教正确率 %'))
    g.line(28,526,1125,526)
    g.txt(27,558,('同一曝光的点略微左右错开  ·  每世界 1,536 个已教目标位置  ·  '+('24 家庭，竖线为 95% 区间' if formal else '开发 2 个家庭，竖线为范围')),20,muted)
    h['learning']=g.save()
    return table
def real(h):
    t=rows(A/'eval_n10/contrasts.csv')
    def diff(m,k,l):
        p=single(t,plus='ph_heads',minus=m,bucket=k)
        return entry(l,p['delta'],p['lo'],p['hi'],1000)
    h['baseline']=forest('baseline','完整模型减去各组','每词损失差（毫 nat）',[-450,-375,-300,-225,-150,-75,0,75],[
        diff(m,'all',l) for m,l in [('p_native_aux','标准逐层 · 辅助'),('p_native_raw','标准逐层 · 无均衡'),('p_native_bal','标准逐层 · 偏置'),
           ('p_shallow_aux','标准逐层 · 浅 V'),('fine_aux','原方案 · fine'),('mixed_aux','原方案 · mixed'),('p_local_shallow','局部首层 · 浅 V'),
           ('ph_heads_gg','只用深层构造查询')]],'DCLM 2,097,152 个目标  ·  五种初始化，配对 95% 区间  ·  不同对照同时改变的因素见分析',False,1)
    h['rotation']=forest('rotation','末层半数头减去全头旋转','每词损失差（毫 nat）',[-2000,-1500,-1000,-500,0,500],[
        diff('ph_all',k,l)for k,l in [('all','整体'),('tail_first','低频首见'),('tail_seen','低频重复')]],
        '相同双来源查询，首层局部，末层浅 V  ·  首见 338,456，重复 81,685  ·  五种初始化，配对 95% 区间',False,1)
    return rows(A/'eval_n10/summary.csv')

def wiki(h):
    t=rows(A/'wiki_n12/paired.csv')
    def difference(c,b,label):
        v=single(t,model='ph_heads',ref='ph_heads_gg',condition=c,bucket=b)
        return entry(label,v['delta'],v['lo'],v['hi'],1000)
    h['wiki']=forest('wiki','双来源查询减去深层查询','每词损失差（毫 nat）',[-50,-40,-30,-20,-10,0,10,20,30],[
        difference('rare','tail_first','绝对差 · 首见'),difference('rare','tail_seen','绝对差 · 重复'),
        difference('transfer','tail_first','迁移差 · 首见'),difference('transfer','tail_seen','迁移差 · 重复')],
        'Wiki 9 主题，3 套训练种子  ·  低频首见 97,830，重复 32,808  ·  线为配对 95% 区间',False,2)

