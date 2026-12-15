"""Write the local dated result and cross-links from measured E04 outcomes."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
from report_e04 import R, Q, FORM, MAIN

def app(path,heading,body):
    old=path.read_text()
    if heading in old:return
    with path.open('a') as f:f.write('\n\n'+heading+'\n\n'+body.strip()+'\n')

def main():
    report=R/'summary_e04_cn.md';content=report.read_text()
    opening=content.split('\n## ',1)[0]
    decisions=[r for r in opening.splitlines() if r[:3] in ('1. ','2. ','3. ','4. ')]
    if [r[:3] for r in decisions]!=['1. ','2. ','3. ','4. ']:raise ValueError('Expected the four measured opening judgments')
    links=f'[完整中文结果]({report}) · [四份原始档案与概率]({R}/cases_e04_cn.md) · [运行收据]({R.parent}/receipts/latest_state.json)'
    p='\n'.join(decisions)
    summary='# E04 合成实体检索的样本效率\n\n'+p+'\n\n'+links+'\n\n[科学问题](../../../problem_anchors/03_spectral_attention_training/anchor_cn.md) · [事前协议](protocol.md) · [指标与实现](detailed_cn.md) · [逐次执行](../../../explore/1203_e04_efficiency/log.md)\n'
    (FORM/'summary_cn.md').write_text(summary)
    source=Q/'person_audit/person_gate.json';risk=json.loads(source.read_text())
    dec='触发四人面板完整三种子重训' if risk['requires_clean_replication'] else '完成固定权重在四人反事实面板的迁移确认'
    checks=json.loads((R.parent/'receipts/latest_state.json').read_text())
    status='、'.join(x['name']+' '+x['state'] for x in checks['jobs'])
    dates=datetime.now(timezone(timedelta(hours=8)))
    app(FORM/'detailed_cn.md','## 完成测量与独立复核',p+'\n\n'+dec+'。'+links+f'\n\n[稀有成本与删失区间]({R}/qwen_efficiency_ratios.csv) · [校验至训练中间每步]({R}/qwen_refined_ratios.csv) · [模型有限损失与词元]({R.parent}/receipts/execution_certificate.md) · [四位人物数据证明]({R.parent}/receipts/clean_panel_verified.json) · [冻结后微型盲面板]({R}/micro_blind/analysis/paired_endpoint.csv)')
    app(MAIN/'explore/1203_e04_efficiency/log.md','### E04 合成实验完成与归档',f'{dates:%m月%d日 %H:%M}（北京时间）。{dec}。\n\n'+p+'\n\n'+links+'\n\n各批次 reserved 作业的终态为 '+status+'。[正式记录](../../experiments/03_spectral_attention_training/E04_efficiency/summary_cn.md)。')
    app(MAIN/'problem_anchors/03_spectral_attention_training/anchor_cn.md','### E04 合成冲突检索的留出结果',dec+'。[正式判决](../../experiments/03_spectral_attention_training/E04_efficiency/summary_cn.md) · [完整过程](../../explore/1203_e04_efficiency/log.md)')

if __name__=='__main__':main()
