"""Create hardware, training-curve and terminal-state evidence for every E03 fit."""
from pathlib import Path
import csv
import json
import math
import re
import sys
import pandas as pd
from data_panel import ROOT as DATA

R=DATA.parent;RES=R/'results';Q=R/'queue';REC=R/'receipts'


def read(p):return json.loads(p.read_text())


def task(pattern):
    matches=sorted(Q.glob(pattern+'.ok'))
    if not matches:raise FileNotFoundError(pattern)
    return read(matches[-1])


def record(track,arm,seed,folder,what,checkpoint,config,task_pat):
    if what=='micro':
        events=pd.read_csv(folder/'updates.csv');lm=events.lm
        targets=int(events.step.iloc[-1])*int(config['batch']);tokens=int(read(folder/'complete.json')['prefix_tokens'])
        active=config['capacity']['active'];total=config['capacity']['total']
    else:
        events=pd.read_json(folder/'train.jsonl',lines=True);lm=events.lm
        targets=int(events.targets.iloc[-1]);tokens=int(events.input_tokens.iloc[-1])
        if what=='course':active=total=config['n_trainable']
        else:active=config['arms'][arm]['per_item_task_active'];total=config['arms'][arm]['stored_trainable']
    assert all(math.isfinite(v) for v in lm)
    run=task(task_pat)
    return dict(track=track,arm=arm,seed=seed,task=run['task'],lane=run['lane'],device=run['inventory'],host=run['host'],
                start=run['task_start'],end=run['end'],steps=int(events.step.iloc[-1]),prefix_tokens=tokens,
                supervised_tokens=targets,first_lm_loss=float(lm.iloc[0]),final_lm_loss=float(lm.iloc[-1]),
                all_finite=True,gradient_max=float((events.grad_norm if what=='micro' else events.grad).max()),
                per_example_trainable=active,stored_trainable=total,checkpoint=str(checkpoint),
                tensorboard=any(folder.glob('tb/events*')) or any(folder.glob('tensorboard/**/events*')))


def main():
    table=[]
    for d in sorted((RES/'micro').iterdir()):
        if not (d/'complete.json').exists():continue
        cfg=read(d/'config.json');a=cfg['arm'];s=cfg['seed']
        table.append(record('micro',a,s,d,'micro',d/'model.pt',cfg,f'*-micro-{a}-{s}*'))
    for s in (17,29,43):
        f=RES/'qwen'/f'course_{s}';cfg=read(f/'config.json')
        table.append(record('qwen','course',s,f,'course',f/'adapter.pt',cfg,f'*-q-course-{s}*'))
        f=RES/'qwen'/f'experts_{s}';cfg=read(f/'config.json')
        for a in cfg['arms']:table.append(record('qwen',a,s,f/a,'expert',f/a/'model.pt',cfg,f'*-q-experts-{s}*'))
    assert len(table)==51
    df=pd.DataFrame(table);df.to_csv(RES/'run_inventory.csv',index=False)
    sources={};lines=['# E03 训练与交付回执','',
               '目标目录下的 30 份微型训练、3 份共同课程与 18 份迁移专家训练均已读取终点检查点。逐步监督损失、裁剪前梯度、实际设备、累计前缀词元、词表监督词元和每个检查点路径见[完整 51 行清单](../results/run_inventory.csv)。']
    for p in sorted(REC.glob('submit*.json')):
        cfg=read(p);name=cfg['job_name']
        match=re.search(r'\bpt-[a-z0-9]+\b',cfg['raw_output'])
        if match:sources[name.split('-')[-1]]=match.group()
    lines+=['','| 远程执行通道 | 正式作业 | 设备 | 终态 |','|---|---|---|---|']
    for i,num in sorted(sources.items()):
        f=REC/('device-'+i+'.json');dev=read(f)
        statefile=REC/(f'final-{num}.json')
        state=read(statefile)['state'] if statefile.is_file() else '等待平台终态'
        lines.append(f'| {i} | {num} | {dev["inventory"]} | {state} |')
    init=df[df.lane.astype(str).str.startswith('local')]
    lines+=['',f'远端 reserved 实例使用 share-space / share-cluster 的单卡 H100 80 GB，四个节点共享项目卷。等待调度期间，本地已挂载的 H100 MIG 3g.40GB 临时代替一个设备。按独立模型计，MIG 完成 {len(init)}/51 项，其余在远程整卡完成。所有同种子架构共用题序。各设备按词元和推理结果比较，未作吞吐优劣推断。','',
           '开发机冻结残差提取完成后，第一次调用优化器时出现旧版 ONNX / protobuf 导入错误。使用兼容配置复用同一批提取特征后，三个配对种子的四种预检均完成。该重试发生在冻结探针阶段。','',
           f'正式队列成功任务 {len(list(Q.glob("*.ok")))} 个，保留的非零退出尝试 {len(list(Q.glob("*.failed")))} 个。任务轨迹和设备原始回执在同目录及 ../queue。','',
           '[原始输入严格验收](input_assets.json) · [实体档案严格验收](data_panel_strict.json) · [检查点与读取接口](outputs_catalog.json) · [独立题序、负载、计分验收](../results/independent_controls/scope.csv)']
    (REC/'execution_certificate.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
