"""Derive execution facts from the local immutable receipts, including failed attempts."""
from pathlib import Path
from measure import *
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
REPO=Path('/data/250010109/Research_System')
DATE=REPO/'research/small-model-moe/main/explore/1216_condition_loop'
EXPERIMENTS=['e11','e05','e12','e06','e13','e07','e14','e08','e15','e09']
def parse(s):return dt.datetime.fromisoformat(s.replace('Z','+00:00'))
def for_experiment(exp):
    res=[]
    for p in (ROOT/exp).glob('*/release/*/certificate.json'):
        c=load(p)
        t=c['platform'];job=t['name'];attempt=c['attempt'];stage=c['stage']
        assert c['jobs']==[job]
        state=t['state']
        assert state in ['SUCCEEDED','FAILED']
        elapsed=(parse(t['complete_time'])-parse(t['start_time'])).total_seconds()
        wait=(parse(t['start_time'])-parse(t['create_time'])).total_seconds()
        success=state=='SUCCEEDED'
        root=p.parents[2]/attempt
        version=c['submitted']['resolved_tuple']
        assert version['QUOTA_TYPE']=='reserved' and version['RESOURCE_PROFILE']=='5090-4-reserved'
        assert (root/'devices.csv').read_text().count('5090')>=4
        ids=c['outputs'] if success else [c['id']]
        ck=[load(ROOT/'registry'/(k+'.json')) for k in ids if k.startswith('ckpt')]
        eng=sum(len(a['members']) for a in ck if 'smoke' in a['id'])
        main=sum(len(a['members']) for a in ck if 'smoke' not in a['id'])
        if success and stage in ('dev','confirm'):
            sample=c['training']['sample_verified']
            seed_count=len([f for f in (root/stage).iterdir() if f.is_dir()])
            assert seed_count=={'dev':4,'confirm':12}[stage]
            if exp.startswith('e1'):
                steps=list((root/stage).glob('*/*/done.json'))
                assert len(steps)==dict(e11=(8 if stage=='dev' else 5),e12=9,e13=7,e14=8,e15=6)[exp]*seed_count
                total=sum(load(f)['tokens'] for f in steps)
                expected=524288*len(steps);assert total==expected
                assert main==3*len(steps)
                n=len(steps);info=f'{n} 条训练，每条 524,288 个答案'
            elif exp in ('e08','e09'):
                n_arms=18 if exp=='e08' else 28
                done=sorted((root/stage).glob('*/*/completed.json'))
                assert main==5*seed_count and len(done)==2*seed_count
                assert all(load(p)['tokens']==1505280 and len(load(p)['arms'])==n_arms for p in done)
                assert all(load(p)['tokens']==229376 for p in (root/stage).glob('*/warm/warm.json'))
                n=seed_count*2*n_arms;total=seed_count*229376+n*1505280
                info=f'{seed_count} 次预热，2 种规则，合计 {n} 条联合训练'
            elif exp=='e07':
                steps=sorted((root/stage).glob('*/*/summary.json'))
                assert main==10*seed_count and len(steps)==3*seed_count
                assert all(load(f)['n']==42 and load(f)['tokens']==143360 for f in steps)
                n=seed_count*42*3
                total=seed_count*229376+n*143360
                auxiliary=sum(load(f)['extra_tokens_per_target']*42 for f in steps)
                assert auxiliary==5080320
                info=f'{seed_count} 次预热，{n} 份单规则，另有 {auxiliary:,} 个诊断目标'
            else:
                stepfiles=sorted((root/stage).glob('*/P3/completed.json'))
                assert len(stepfiles)==seed_count
                h=load(stepfiles[0]);n_each=19 if exp=='e05' else 18
                n2=seed_count*42*9 if exp=='e05' else 0
                n3=seed_count*n_each
                assert main==seed_count*(21 if exp=='e05' else 3)
                assert all(load(f)['tokens']==1505280 for f in stepfiles)
                assert all(load(f)['tokens']==229376 for f in (root/stage).glob('*/warm/warm.json'))
                if n2:assert len(list((root/stage).glob('*/P2_*/summary.json')))==9*seed_count
                n=n2+n3;total=n2*35840+n3*1505280+seed_count*229376
                info=f'{seed_count} 次共同预热，'+(f'{n2} 份单规则，' if n2 else '')+f'{n3} 份共同训练'
        elif success and stage=='audit' and exp=='e09':
            b=c['training']['replay']
            assert main==8 and len(b)==4 and sum(a['steps'] for a in b)==7056
            n=0;total=0;sample=c['training']['sample_verified']
            info='4 次原路重放，28 组同步，合计 7,056 步。8 份步前后状态。不新增训练样本'
        else:
            n=0;total=0;sample=None
            info=('冻结 16 个模型，新增训练步 0' if success else '开发中断，原始文件另存，不重复计入')
        res.append(dict(exp=exp.upper(),stage=stage,attempt=attempt,job=job,status=state,start=t['start_time'],duration=int(elapsed),
              queue=int(wait),sources=','.join(c['inputs']),checkpoint_files=main,engineering_files=eng,
              trajectories=n,valid_targets=total,info=info,outputs=','.join(ids),certificate=str(p),sample=sample or '',code_sha256=c['code_sha256']))
    return sorted(res,key=lambda x:x['start'])
def ledger(complete=False):
    rows=sorted(sum([for_experiment(e) for e in EXPERIMENTS],[]),key=lambda x:x['start'])
    if complete:
        for e in EXPERIMENTS:
            actual=[v['stage'] for v in rows if v['status']=='SUCCEEDED' and v['exp']==e.upper()]
            assert sorted(actual)==sorted((['confirm'] if e in ['e07','e14','e08','e15','e09'] else ['dev','confirm'])+(['swap'] if e in ['e11','e13'] else ['audit'] if e=='e09' else [])),(e,actual)
    lines=['# 条件复用与参数更新的执行证据','',
    '[研究记录](log.md) · [程序](../../../../../Projects/small-model-moe/code/1216_condition_loop/) · [执行盘]('+str(ROOT)+')','',
    '各阶段一次使用同一节点的四张 RTX 5090 Reserved。机器时间取平台开始至结束，含环境与写盘。排队列从提交算到平台开始。起始时刻为上海时间。每卡分别处理不同世界，各臂不做跨卡梯度平均。','',
    '| 实验和阶段 | 平台回执 | 状态 | 开始 | 排队秒 | 运行秒 | 主状态文件 / 工程 | 内容 |',
    '|---|---|---|---:|---:|---:|---:|---|']
    for z in rows:
        clock=(parse(z['start'])+dt.timedelta(hours=8)).strftime('%m-%d %H:%M:%S')
        lines.append('| {exp} {stage} {attempt} | [{job}]({certificate}) | {status} | '.format(**z)+clock+' | {queue} | {duration} | {checkpoint_files} / {engineering_files} | {info} |'.format(**z))
    lines+=['','## 复核入口','',
        '点平台编号可读开始和结束时间、执行命令、实际 GPU、训练计数、源码与协议哈希、状态和严格检查回执。每个阶段的 `release` 目录留有原程序和预览，原目录下的 `checked.json` 是作业端输入检查。`registry` 的同名 JSON 给出每一份状态或读数的字节数、路径与 SHA256。','',
        'E11、E12、E13、E14、E15 的一次有效监督是末尾一个口令。E05、E06、E07、E08、E09 是每句完整的 14 个有效预测词。一次共享预热 229,376 个目标。E05 单规则副本各自 35,840 个，联合训练各自 1,505,280 个。E06 的压低默认词对照不另算训练。E07 每副本 143,360 个，重放副本不进入训练总数。多臂批量运行的同一训练文本不等于额外的独立数据。单位不混算。','',
        '每世界有一条独立的采样与初始化序列。配对取差在世界内部完成。工程、开发和失败重试均不补入独立确认的分母。所有技术通过只说明可追溯和可复核。研究者科学裁定 Unknown。','',
        '| 阶段 | 输入标识 | 状态与读数标识 | 运行目录 |','|---|---|---|---|']
    for row in rows:
        p=Path(row['certificate'])
        src='<br>'.join('`'+t+'`' for t in row['sources'].split(','))
        out='<br>'.join('[`'+t+'`]('+str(ROOT/'registry'/(t+'.json'))+')' for t in row['outputs'].split(','))
        lines.append('| {exp} {stage} {attempt} | '.format(**row)+src+' | '+out+' | [文件]('+str(p.parents[2]/row['attempt'])+') |')
    q=OUT/'execution';q.mkdir(parents=True,exist_ok=True)
    store(q,'jobs',rows)
    (DATE/'executions.md').write_text('\n'.join(lines)+'\n')
    print('Ledger',len(rows),'jobs',sum(t['duration'] for t in rows),'seconds')
if __name__=='__main__':ledger('--complete' in sys.argv)
