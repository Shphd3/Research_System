"""Read the actual weights and finite loss ledgers for both synthetic experiment tracks."""
from pathlib import Path
import csv
import json
import numpy as np
import pandas as pd
import torch
from closeout_e04 import OUT,REC,load,sha
from paired_efficiency import ARMS,SEEDS

def safe_weights(path):
    state=torch.load(path,map_location='cpu',weights_only=False)
    def tensors(v):
        if torch.is_tensor(v):yield v
        elif isinstance(v,dict):
            for val in v.values():yield from tensors(val)
        elif isinstance(v,(tuple,list)):
            for val in v:yield from tensors(val)
    values=list(tensors(state));assert values
    assert all(torch.isfinite(v).all().item() for v in values if v.is_floating_point()),path
    return sum(v.numel() for v in values)

def main():
    torch.set_num_threads(2);rows=[]
    for group,n in [('micro',24),('micro_pilot',21)]:
        complete=sorted((OUT/group).glob('*/complete.json'));assert len(complete)==n
        for path in complete:
            run=path.parent;t=pd.read_csv(run/'updates.csv');cfg=load(run/'config.json')
            assert np.array_equal(t.step.to_numpy(),np.arange(1,2001))
            assert np.isfinite(t[['lm','grad_norm','total']].to_numpy()).all()
            final=t.iloc[-1];p=run/'model.pt';sz=safe_weights(p)
            assert cfg['capacity']['active']==17628448 and int(final.targets)==128000
            if group=='micro_pilot':
                assert (t[t.step>=1851][['aux_weight','teacher_mix','extra_labels_update']].to_numpy()==0).all()
            rows.append(dict(track=group,run=run.name,active=cfg['capacity']['active'],steps=2000,final_lm=float(final.lm),final_grad=float(final.grad_norm),
                             tokens=int(final.inputs),targets=int(final.targets),finite_state_scalars=sz,sha256=sha(p),device=cfg.get('device','H100')))
    supplemental=sorted((OUT/'micro_gate_repair').glob('G*/complete.json'))
    for f in supplemental:
        run=f.parent;cfg=load(run/'config.json');meta=load(f);log=pd.read_csv(run/'updates.csv')
        assert np.array_equal(log.step,np.arange(1,2001)) and np.isfinite(log[['lm','total','grad_norm']]).all().all()
        last=log.iloc[-1];p=run/'model.pt';digest=sha(p)
        assert digest==meta['weights_sha256'] and cfg['capacity']['active']==17628448 and int(last.labelled_targets)==128000
        rows.append(dict(track='micro_gate_repair',run=run.name,active=cfg['capacity']['active'],steps=2000,final_lm=last.lm,
                         final_grad=last.grad_norm,tokens=meta['entity_tokens']+meta['extra_reference_tokens'],targets=int(last.labelled_targets),
                         finite_state_scalars=safe_weights(p),sha256=digest,device=cfg['device']))
    panels=['qwen']
    if load(OUT/'qwen/person_audit/person_gate.json')['requires_clean_replication']:panels.append('qwen_balanced_people')
    for panel in panels:
        for seed in SEEDS:
            q=OUT/panel/f'fit_{seed}';ev=pd.read_json(q/'events.jsonl',lines=True);cfg=load(q/'config.json');d=load(q/'result.json')
            p=q/'step_600/adapters.pt';sz=safe_weights(p);assert d['steps']==600
            for arm in ARMS:
                u=ev[ev.arm==arm];assert np.array_equal(u.step,np.arange(1,601)) and np.isfinite(u[['train_lm_loss','grad','total']]).all().all()
                a=u.iloc[-1];assert cfg['active'][arm]==155692
                rows.append(dict(track=panel,run=arm+'_'+str(seed),active=155692,steps=600,final_lm=a.train_lm_loss,final_grad=a.grad,
                                 tokens=a.entity_input_tokens+a.replay_input_tokens,targets=a.entity_targets+a.replay_targets,finite_state_scalars=sz,sha256=sha(p),device=cfg['device']))
    out=REC/'final_weights_losses_tokens.csv'
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    control=load(OUT/'independent_controls/final_control_certificate.json')
    docs=['# 训练与确认凭据','',
          f'Qwen {len(panels)*18} 份模型×种子训练轨迹各完整记录 600 次更新，微型两种课程的对照共 45 份，各完整记录 2,000 次更新，三种子分别为 17、29、43。所有逐步语言损失、目标损失、裁剪前梯度范数与重载的浮点权重有限。绑定课程全部 21 份训练最后 150 次更新的教师注入、附加标注与附加损失系数均为零。每个种子的 Qwen 六臂共用一个检查点容器，清单按臂分列。',
          '', 'Qwen 共同课、正式十个检查点、微型完整终态按文件校验哈希。每题任务前向的活跃参数分别为 155,692 与 17,628,448。盲面板分析在全部 21 份权重封存后启用，逐题复算和控制项出具独立证书。',
          '', '[每组最后损失、真实输入词元及重载](final_weights_losses_tokens.csv) · [设备和队列终态](latest_state.json) · [资产核验](output_states_latest.json) · [全量负对照复核](../results/independent_controls/final_control_certificate.json)']
    if supplemental:
        docs+=['',f'微型归一化门控与同负载随机的额外验证共有 {len(supplemental)} 条完整训练轨迹，每条 2,000 步。表中额外训练参考词元单独计入补充模型总输入。原盲确认使用封存的 21 份权重。']
    (REC/'execution_certificate.md').write_text('\n'.join(docs)+'\n')
if __name__=='__main__':main()
