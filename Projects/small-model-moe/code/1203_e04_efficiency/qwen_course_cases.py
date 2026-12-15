"""Render the held-aside hop diagnostic and four exact text changes, separately from formal tests."""
import json
from pathlib import Path
import numpy as np
from qwen_binding import fact,token_id
from qwen_common import OUT,ROOT


def run():
    folder=OUT/'hop_diagnostic_single_17'
    files={s:folder/f'{s:04}_16per.npz' for s in (400,1600)}
    docs=[json.loads(l) for l in (ROOT/'data_qwen_single/diagnostic.jsonl').open()]
    lines=['# 在两跳裸码档案上，模型会分别查出两跳，怎样验证它会把它们接起来？','',
      '这 256 个档案独立于课程校准、起点保留题和正式确认集。每个频次、每个族各 16 题。以下结果使用单行裸码初始课程的种子 17，更换第二跳代码前后用同样的四个词元计分。这里使用单行课程的第 400 与第 1,600 步；正式专家另从通过起点门槛的三个共同检查点出发。','',
      '| 课程步数 | 频率 | 数量 | 直接回答双对 | 第一跳实体两次正确 | 给定实体后泛指提问双对 | 给定实体并点明文件的双对 | 两个子问题都对而原题未双对 |',
      '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s,fp in files.items():
        with np.load(fp) as z:
            freq=z['orig__frequency']
            for f in (16,8,3,1):
                mask=freq==f
                both={p:z['orig__'+p+'_correct']&z['key_edit__'+p+'_correct'] for p in ('answer','bridge','known_u_generic','known_u_color')}
                extra=(both['bridge']&both['known_u_color']&~both['answer'])[mask]
                cc=[int(mask.sum())]+[int(v[mask].sum()) for v in both.values()]+[int(extra.sum())]
                lines.append('| '+' | '.join(map(str,[s,f,*cc]))+' |')
    lines+=['','给定真实实体与文件名会改变任务难度。原始问句需要从两个操作码确定文件并自行找出实体；“给定实体并点明文件”只检验能否在一张已知表内查对代码。两个子问题分别答对，仍不足以断言模型在直接答完整问题时完成了中间传递。','',
       '以下每族选择行号最小、第一跳与明确的第二跳两次均正确、普通问题未双对的稀有案例。所有概率都是该版本正确代码在同一题四个候选中的归一化概率。','']
    with np.load(files[1600]) as z:
        for f in range(4):
            direct=z['orig__answer_correct']&z['key_edit__answer_correct']
            easy=z['orig__bridge_correct']&z['key_edit__bridge_correct']&z['orig__known_u_color_correct']&z['key_edit__known_u_color_correct']
            sel=np.flatnonzero((z['orig__frequency']==1)&(z['orig__family']==f)&easy&~direct)
            j=sel[np.argmin(z['orig__row_id'][sel])];rid=int(z['orig__row_id'][j]);d=docs[rid]
            old=d['versions']['orig'];new=d['versions']['key_edit']
            q=(token_id(d['query_alias']),f//2);k=(token_id(d['u']),2+f%2)
            def evidence(v,address):return next(t for t in v['text'].splitlines() if fact(t) and fact(t)[:2]==address)
            lines.extend([f"## F{f}　{d['id']}",'',f"问句 `{d['question']}`，人物别名 `{d['query_alias']}`，四个候选为 {', '.join(d['choices'])}。",'',
                '| 读到的证据或得分 | 原档案 | 关键编辑 |','|---|---|---|',
                f"| 第一跳的原句 | {evidence(old,q)} | {evidence(new,q)} |",
                f"| 第二跳的原句 | {evidence(old,k)} | {evidence(new,k)} |",
                f"| 正确代码 | {old['answer']} | {new['answer']} |"])
            for t,label in [('answer','普通题给正确代码的概率'),('bridge','单问第一跳时给正确实体的概率'),('known_u_generic','附上实体后泛指“它的属性”的正确代码概率'),('known_u_color','附上实体并点明文件的正确代码概率')]:
                lines.append(f"| {label} | {z['orig__'+t+'_p4'][j]:.2%} | {z['key_edit__'+t+'_p4'][j]:.2%} |")
            lines.append('')
    lines+=['原始前缀、代码交换位置与两种金标均见独立面板。完整探针逐头记录 6 层内两个标准证据词元及两条事实句尾的注意力质量。[独立诊断题](../../data_qwen_single/diagnostic.jsonl) · [400 步逐题数据](hop_diagnostic_single_17/0400_16per.npz) · [1,600 步逐题数据](hop_diagnostic_single_17/1600_16per.npz)','']
    (OUT/'course_diagnostics_cn.md').write_text('\n'.join(lines))


if __name__=='__main__':run()
