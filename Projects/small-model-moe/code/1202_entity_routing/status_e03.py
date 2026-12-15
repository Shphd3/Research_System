"""Human-readable, evidence-backed status for the E03 run on shared storage."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd
from data_panel import ROOT as DATA

RUN = DATA.parent
RES = RUN/'results'
SEEDS = (17,29,43)
ARMS = ('G1','G2','G3','G4','G4free','G5gate','G5cluster','G6oracle','G6gate','G6cluster')
STAGES = ('course','experts')
LABELS = {'G1':'普通 Dense','G2':'共享 KV 单路','G3':'真族末层读出/MLP','G4':'真族正交 Q/O',
          'G4free':'真族 Q/O 零正则','G5gate':'学习门控 Q/O','G5cluster':'热身聚类 Q/O',
          'G6oracle':'匹配真族负载随机','G6gate':'匹配门控负载随机','G6cluster':'匹配聚类负载随机'}


def recent_step(p,field=None):
    if not p.exists() or not p.stat().st_size:return None
    if p.suffix=='.csv':
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-8192));c=f.read().decode().splitlines()
        for l in reversed(c):
            try:return int(l.split(',')[0])
            except ValueError:pass
    if p.suffix=='.jsonl':
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-16384));c=f.read().decode().splitlines()
        for l in reversed(c):
            try:return int(json.loads(l)['step'])
            except (ValueError, KeyError):pass
    return None


def state(folder, receipt, update, ids):
    if (folder/receipt).exists():
        result=json.loads((folder/receipt).read_text())
        q='；课程'+('通过' if result['gate'] else '未达门槛') if 'gate' in result else ''
        return '完成'+q
    if (folder/'fit.json').exists():
        views=len(list(folder.glob('d*.npz')))
        return f'训练完成，{views}/15 测试视图'+('，复核 Wiki' if views==15 else '')
    if (folder/'model.pt').exists() and (folder/'predictions').is_dir():
        return f'训练完成，{len(list((folder/"predictions").glob("*.npz")))}/15 测试视图'
    n=recent_step(folder/update)
    if n is not None:return f'训练 {n} 步'
    if folder.exists() and list(folder.glob('config.json')):return '已开始'
    if ids:
        for task in sorted(ids,reverse=True):
            if task.with_suffix('.ok').exists():return '任务退出，核验产物'
            if task.with_suffix('.failed').exists():return '运行报错'
            if task.with_suffix('.claim').exists():return '设备已领取'
        return '已入队'
    return '等待配对来源'


def main():
    queue=RUN/'queue'
    docs=['# E03 分项进度','',datetime.now(timezone.utc).strftime('最近一次读取 %Y-%m-%d %H:%M UTC')+'。每个“完成”读取自对应实验的终点回执。','',
          '数据审计与冻结 L13 跨问法探针均已交付。[数据审计](../data/data_audit.md) · [逐字示例](../data/sample_cases.md)','',
          '| 微型模型 | 种子 17 | 种子 29 | 种子 43 |','|---|---|---|---|']
    for a in ARMS:
        cells=[state(RES/'micro'/f'{a}_{s}','complete.json','updates.csv',list(queue.glob(f'*-micro-{a}-{s}*.task'))) for s in SEEDS]
        docs.append('| '+' | '.join((a+' '+LABELS[a],*cells))+' |')
    docs+=['','| Qwen3-0.6B | 种子 17 | 种子 29 | 种子 43 |','|---|---|---|---|']
    for a in STAGES:
        cells=[state(RES/'qwen'/f'{a}_{s}','result.json','train.jsonl' if a=='course' else 'shared/train.jsonl',list(queue.glob(f'*-q-{a}-{s}*.task'))) for s in SEEDS]
        title='共同读取课程' if a=='course' else '共享、末层、真族、门控及两个随机对照；15 视图与 Wikipedia'
        docs.append('| '+' | '.join((title,*cells))+' |')
    devices=list((RUN/'receipts').glob('device-*.json'))
    done=list(queue.glob('*.ok'));fail=list(queue.glob('*.failed'))
    docs+=['',f'实际设备回执 {len(devices)}/4，退出成功的任务 {len(done)}，留档的失败尝试 {len(fail)}。','',
           '四份远程请求为 pt-tzn62lz8、pt-gtp532c6、pt-s42zohv8、pt-oxb137ol。']
    dest=RES/'progress_cn.md';tmp=dest.with_suffix('.tmp');tmp.write_text('\n'.join(docs)+'\n');tmp.replace(dest)

if __name__=='__main__':main()
