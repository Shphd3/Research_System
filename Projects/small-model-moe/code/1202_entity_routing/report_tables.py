"""Generate the denominated experiment tables used in the Chinese E03 synthesis."""
from pathlib import Path
import numpy as np
import pandas as pd
from data_panel import ROOT as DATA

R=DATA.parent/'results'
M=R/'micro/analysis'
Q=R/'qwen'
ML={'G1':'普通 Dense','G2':'共享 KV 单路','G3':'真族末层 MLP','G4':'真族正交 Q/O','G4free':'真族 Q/O 零正则','G5gate':'8 维门控 Q/O','G5cluster':'热身聚类 Q/O','G6oracle':'随机 Q/O，匹配真族','G6gate':'随机 Q/O，匹配门控','G6cluster':'随机 Q/O，匹配聚类'}
QL={'course':'共同课程','shared':'共享 Q/O','readout':'真族末层读出','oracle':'真族正交 Q/O','gate':'8 维门控 Q/O','random_oracle':'随机 Q/O，匹配真族','random_gate':'随机 Q/O，匹配门控'}


def one(df,**kwargs):
    v=df
    for k,w in kwargs.items():
        v=v[v[k].isna()] if w is None else v[v[k]==w]
    if len(v)!=1:raise ValueError((kwargs,len(v)))
    return v.iloc[0]


def ci(row,scale=100,digits=2,signed=False):
    fmt=('+' if signed else '')+'.'+str(digits)+'f'
    return f'{row["mean"]*scale:{fmt}} [{row["lo"]*scale:{fmt}}, {row["hi"]*scale:{fmt}}]'


def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join('---' for _ in head)+'|',
                       *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def main():
    micro=pd.read_csv(M/'metrics.csv')
    q=pd.read_csv(Q/'performance.csv')
    c=pd.read_csv(Q/'wikipedia.csv')
    mdelta=pd.read_csv(M/'paired_arms.csv')
    qd=pd.read_csv(Q/'paired_differences.csv')
    th=pd.read_csv(M/'threshold_by_seed.csv')
    sel=['底座或路由','全体原题','高频原题','稀有原题','稀有 16 选','稀有关键双对','稀有无关双对（精确同距）','稀有 +128 原题','稀有 +256 原题']
    def mic(a,metric='accuracy',d=0,g='rare'):
        return ci(one(micro,arm=a,metric=metric,distance=d,group=g))
    def qw(a,metric='accuracy',d=0,g='rare',score='pred4'):
        return ci(one(q,arm=a,metric=metric,distance=d,scope=g,score=score))
    mr=[];qr=[]
    for a,label in ML.items():
        mr.append([a+' '+label,mic(a,g='all'),mic(a,g='high'),mic(a),mic(a,'acc16'),
                   mic(a,'key_both'),mic(a,'irrel_both_exact'),mic(a,d=128),mic(a,d=256)])
    for a,label in QL.items():
        qr.append([label,qw(a,g='all'),qw(a,g='high'),qw(a),qw(a,score='pred16'),qw(a,'key_edit_success'),
                   qw(a,'control_stability_exact_distance'),qw(a,d=128),qw(a,d=256)])
    h=['比较（前减后）','稀有原题差，pp','稀有关键双对差，pp','+128 原题差，pp','+256 原题差，pp']
    mp=[];qp=[]
    for a,b in [('G4','G3'),('G4','G1'),('G4','G2'),('G4','G4free'),('G4','G6oracle'),('G5gate','G6gate'),('G5cluster','G6cluster')]:
        mp.append([f'{a} − {b}',*[ci(one(mdelta,arm=a,baseline=b,group='rare',metric=m,distance=d),signed=True) for d,m in ((0,'accuracy'),(0,'key_both'),(128,'accuracy'),(256,'accuracy'))]])
    for a,b in [('oracle','readout'),('oracle','shared'),('oracle','random_oracle'),('gate','random_gate'),('readout','shared'),('shared','course')]:
        qp.append([f'{QL[a]} − {QL[b]}',*[ci(one(qd,arm=a,control=b,scope='rare',score='pred4',metric=m,distance=d),signed=True) for d,m in ((0,'accuracy'),(0,'key_edit_success'),(128,'accuracy'),(256,'accuracy'))]])
    wt=[];eff=[]
    for a,label in QL.items():
        rr=one(c,arm=a,control=None,metric='NLL')
        d=one(c,arm=a,control='frozen_native',metric='delta_NLL')
        cd= '—' if a=='course' else ci(one(c,arm=a,control='course',metric='delta_NLL'),scale=1,digits=3,signed=True)
        wt.append([label,ci(rr,scale=1,digits=3),ci(d,scale=1,digits=3,signed=True),cd])
    for a,label in ML.items():
        vv=th[th.arm==a].sort_values('seed')
        record=[]
        for v in vv.itertuples():
            if np.isfinite(v.first_tokens):
                record.append(f'{int(v.first_tokens):,} / '+(f'{int(v.two_consecutive_first_tokens):,}' if np.isfinite(v.two_consecutive_first_tokens) else '未持续'))
            else:record.append(f'未达（{int(v.last_tokens):,}）')
        eff.append([a+' '+label,*record])
    sections=[
     ('微型模型终点评测',table(sel,mr)),('微型模型配对差',table(h,mp)),
     ('微型模型稀有 70% 首次观测 / 连续两次达标的首点',table(['模型','种子 17 / 输入词元','种子 29 / 输入词元','种子 43 / 输入词元'],eff)),
     ('Qwen 终点评测',table(sel,qr)),('Qwen 配对差',table(h,qp)),
     ('Wikipedia 保持性',table(['架构','NLL，nat/词元','相对原始冻结模型的变化','相对共同课程的变化'],wt))]
    lines=['# E03 全部分组与决定性对照','',
     '三个模型种子为 17、29、43。每个种子测试 4,096 道原题，高频和稀有各 1,024 道。除效率和 Wikipedia 外，表中为百分数或百分点及种子×规则族 1,000 次配对自举 95% 区间。每次抽样使两个架构使用相同的种子、题族和题目。稀有指每族训练频次最低的问法。关键双对要求改关键事实前后分别答对各自金标；无关双对要求在同距离无关交换的自身参考与编辑中均答对。','',
     '距离版重复使用同一道题的两跳证据，在档案末尾追加精确量长的实体活动。表中 16 选不给候选集合提示。全词表、所有频次、三种距离上的全部编辑与同一原题的无关控制见[微型原表](micro/analysis/metrics.csv)和[迁移原表](qwen/performance.csv)。']
    for title,t in sections:lines+=['','## '+title,'',t]
    (R/'comparisons_1203_cn.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
