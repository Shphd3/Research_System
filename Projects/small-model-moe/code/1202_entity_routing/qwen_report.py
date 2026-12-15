"""Render the Qwen transfer report from row-paired measurements."""
import csv
import json
import numpy as np
from data_panel import ROOT as DATA,load_panel

OUT=DATA.parent/'results'/'qwen'
SEEDS=(17,29,43)
NAMES={'course':'共同读取课程','shared':'共享 Q/O','readout':'真族末层读出','oracle':'真族 Q/O','gate':'无标签门控 Q/O',
       'random_oracle':'匹配真族负载的随机 Q/O','random_gate':'匹配门控负载的随机 Q/O'}


def table(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))


def match(rows,**kw):
    ans=[x for x in rows if all(x[k]==str(v) for k,v in kw.items())]
    if len(ans)!=1:raise ValueError((kw,len(ans)))
    return ans[0]


def interval(r,po=100,decimal=1,signed=False):
    fmt=('{:+' if signed else '{:')+'.'+str(decimal)+'f}'
    return fmt.format(float(r['mean'])*po)+' ['+', '.join(fmt.format(float(r[k])*po) for k in ('lo','hi'))+']'


def percent(x):return f'{100*float(x):.1f}%'


def cases():
    with (OUT/'case_pairs.jsonl').open() as stream:records=[json.loads(l) for l in stream]
    frozen=table('frozen_eight_cases_cpu.csv') if (OUT/'frozen_eight_cases_cpu.csv').exists() else []
    pair=json.loads((DATA/'case_pairs.json').read_text())['pairs'];lines=['# Qwen 逐题复查','',
        '每族取一对高频和稀有问法。选题在模型打分前完成，匹配人物、中间实体和编辑前后的两个答案。正文展示配对种子 17，逐题档另含种子 29、43，全 16 类及全词表金标概率。概率列均给当前题面金标在本族四个答案中的概率，叶号采用 0–3。','']
    for p in pair:
        lines+=['## F'+str(p['family'])+' · '+p['person']+' → '+p['u']+' → '+p['orig']+' / '+p['flip'],'',
               f"高频与稀有题到第二跳证据的距离分别为 {p['common_distance']}、{p['rare_distance']} 个词元。",'']
        for l in ('common','rare'):
            ix=p[l+'_id'];data=[r for r in records if r['case']==ix and r['seed']==17];d=data[0]
            lines+=['### '+('高频 ' if l=='common' else '稀有 ')+ix,'','```text',d['orig'],'```','']
            # A line can hold several statements. Print differences as full sentences.
            import re
            split=lambda p:re.split(r'(?<=[.!?])\s+|\n+',p.strip())
            before=split(d['orig'])
            for flag,text in [('关键',d['key_edit']),('无关',d['irrel_edit'])]:
                after=split(text);diff=[(old,new) for old,new in zip(before,after) if old!=new]
                if len(before)!=len(after) or not diff:lines+=['**'+flag+'修改**','',text,'']
                else:
                    for old,new in diff:lines+=['**'+flag+'修改**  '+old+' → '+new,'']
            if frozen:
                ff=[match(frozen,case=ix,variant=v) for v in ('orig','key_edit','irrel_edit')]
                lines+=['在共同课程训练之前，冻结 Qwen 在原题、关键编辑和无关编辑上的四选预测及金标概率分别为 '+
                        '、'.join(r['pred4']+'／'+percent(r['p4_gold']) for r in ff)+'。此项预训练参照在 CPU 上独立重放。','']
            lines+=['| 训练组 | 原题预测／金标概率 | 关键修改预测／新金标概率 | 无关修改预测／金标概率 | 叶号（原／改关键／改无关） |',
                   '|---|---|---|---|---|']
            for r in data:
                def cell(v):return r[v+'_pred']+' ／ '+percent(r[v+'_gold_probability'])
                route='／'.join('—' if r[v+'_route']<0 else str(r[v+'_route']) for v in ('orig','key_edit','irrel_edit'))
                lines.append('| '+' | '.join([NAMES[r['arm']],cell('orig'),cell('key_edit'),cell('irrel_edit'),route])+' |')
            lines+=['']
    (OUT/'qwen_cases_cn.md').write_text('\n'.join(lines)+'\n')


def main():
    perf=table('performance.csv');diff=table('paired_differences.csv');w=table('wikipedia.csv');rout=table('routes.csv')
    fp=table('fp32_checks.csv');hit=table('threshold70.csv')
    gates=json.loads((OUT/'course_gates.json').read_text()); val=load_panel('val')
    def score(a,metric='accuracy',d=0,scope='rare',choice='pred4'):
        return match(perf,arm=a,metric=metric,distance=d,scope=scope,score=choice)
    def effect(a,b,metric='accuracy',d=0,scope='rare',choice='pred4'):
        return match(diff,arm=a,control=b,metric=metric,distance=d,scope=scope,score=choice)
    def wi(a,b='frozen_native'):
        return match(w,arm=a,control=b,metric='delta_NLL' if b else 'NLL')
    def rule(row,better,worse,ambiguous):
        if float(row['lo'])>0:return better
        if float(row['hi'])<0:return worse
        return ambiguous
    cor=effect('oracle','readout');key=effect('oracle','readout','key_edit_success');gr=effect('gate','random_gate')
    wr=wi('gate');allpassed=all(g['gate'] for g in gates)
    high4='{}/3 个种子通过预设基础读取门槛'.format(sum(g['gate'] for g in gates))
    qodec=rule(cor,'真族 Q/O 的稀有原题准确率高于真族末层读出','真族末层读出的稀有原题准确率高于真族 Q/O','稀有原题准确率尚不能区分真族 Q/O 与真族末层读出')
    gdec=rule(gr,'自动路由的稀有原题准确率高于同负载随机','自动路由的稀有原题准确率低于同负载随机','自动路由与同负载随机在稀有原题上的差异仍未确定')
    wdec=rule(wr,'Wikipedia NLL 上升','Wikipedia NLL 下降','Wikipedia NLL 的变化区间覆盖零，尚无预设等效界值')
    lines=['# 轨二　预训练 Qwen3-0.6B 的两跳检索与专家训练','',
           high4+'。'+('' if allpassed else '下表包含门槛未过种子的迁移诊断。'),
           qodec+'，配对差为 '+interval(cor,signed=True)+' 个百分点，关键编辑前后均答对的配对差为 '+interval(key,signed=True)+' 个百分点。',
           gdec+'，配对差为 '+interval(gr,signed=True)+' 个百分点。',
           '可部署的门控模型相对原始冻结 Qwen 的 '+wdec+'，变化为 '+interval(wr,1,3,True)+' nat/词元。','',
           '## 模型学会了哪一步','',
           '每题先从人物查工作地点、队伍、物品或导师，再从该实体查第二个事实。普通问句以 `Answer:` 结束。共同课程只在高频的 16、8 两档训练，六个中层的 Q/K/V 秩 16 适配器同时预测原题答案和另一探问的中间实体。显式的金标中间实体只出现在额外诊断位置；原题答案位置在其之前。','',
           '每 50 步在固定验证行检查一次。高频四选准确率达到 70% 且全验证题十六选准确率达到 60%，连续两次达到后在独立验证集 2,048 题复核。600 步未达时执行 300 步修复课程，把给定中间实体的第二跳作为附加监督。','',
           '| 种子 | 结束步 | 训练输入词元 | 门槛 | 高频原题四选 | 全题十六选 | 第一跳四选 | 已知中间实体时的第二跳四选 |','|---:|---:|---:|---|---:|---:|---:|---:|']
    for g in gates:
        with np.load(OUT/f"course_{g['seed']}"/'validation_full.npz') as p:
            conditional=np.mean(p['pred_y_given_u']==val['answer_ids'])
        v=g['validation'];lines.append('| '+' | '.join([str(g['seed']),str(g['step']),f"{g['input_tokens']:,}",'通过' if g['gate'] else '未过',
                                      percent(v['high_pred4']),percent(v['all_pred16']),percent(v['all_u4']),percent(conditional)])+' |')
    vstat=table('course_validation_ci.csv')
    lines+=['','三个种子合并，课程后原题的十六选准确率为 '+interval(match(vstat,metric='pred16',scope='all'))+
            '%。课程训练从未见过的稀有问法在族内四选达到 '+interval(match(vstat,metric='pred4',scope='rare'))+
            '%，在完整词表直接选金标词达到 '+interval(match(vstat,metric='pred_vocab',scope='rare'))+'%。']
    lines+=['','## 在同一组词元上比较检索与读出','',
         '每个种子内，各组起于同一个课程检查点，之后见到完全相同的 400 个批次、12,800 道训练题。所有组在完整词表上计算答案交叉熵。真族 Q/O 和真族末层读出在训练和合成测试都获得相同的族标签。自动门控只读当前作答位置进入 L12 的残差向量。','',
         'Q/O 专家只在答前位置读取六层完整因果前缀。每个中层共享根与选中叶独立计算注意力，再合并写入，每支使用秩 2 更新；共享单路采用秩 4。前缀其他位置沿共同课程的原生 K/V 计算。末层读出在冻结最终隐状态上应用一个秩 72 的映射。三者每题实际使用 147,456 个适配参数，另有 8,236 个共同的增益／门控参数。总存储量与实际计算量因分支位置而异。','',
         '每族四个答案词互异。族内四选能检验模型找出哪项属性，全十六选检验能否同时辨认答案所属的族。下面均为每种子 1,024 道稀有原题，括号中为配对 95% 区间。','',
         '| 组别 | 原题四选 (%) | 原题十六选 (%) | 原题全词表 (%) | 关键编辑双对 (%) | 精确同距无关编辑双对 (%) |','|---|---:|---:|---:|---:|---:|']
    for a in NAMES:
        entries=[interval(score(a)),interval(score(a,choice='pred16')),interval(score(a,choice='pred_vocab')),
                 interval(score(a,'key_edit_success')),interval(score(a,'control_stability_exact_distance'))]
        lines.append('| '+' | '.join([NAMES[a],*entries])+' |')
    lines+=['','相对直接使用共同课程检查点，真族 Q/O 在稀有原题上的配对变化为 '+interval(effect('oracle','course'),signed=True)+
            ' 个百分点，关键修改双对率变化为 '+interval(effect('oracle','course','key_edit_success'),signed=True)+' 个百分点。']
    shared=effect('oracle','shared','key_edit_success');shuffled=effect('oracle','random_oracle','key_edit_success')
    lines+=['','对稀有题的关键修改双对，真族 Q/O 相对共享 Q/O 的差为 '+interval(shared,signed=True)+
            ' 个百分点，相对真族负载匹配随机 Q/O 的差为 '+interval(shuffled,signed=True)+
            ' 个百分点。'+('两个区间都跨零。当前比较支持在回答查询时调整 Q/O，按真实规则分专家能否再带来独立增益仍待证实。'
                    if float(cor['lo'])>0 and all(float(x['lo'])<=0<=float(x['hi']) for x in (shared,shuffled)) else '')]
    lines+=['','关键编辑交换目标属性后，当同一基题的原答案和新答案都预测正确，计一次双对。同距无关控制独立使用语义等价重排后的未改、已改两题；两个被改词的绝对词元位置精确对应关键编辑。各组还保留基于原题、位置相差不超过两个词元的无关编辑。','',
            '## 距离和路由','',
            '| 稀有组 | 原距离关键双对 (%) | 加 128 词元 (%) | 加 256 词元 (%) |','|---|---:|---:|---:|']
    for a in NAMES:lines.append('| '+' | '.join([NAMES[a],*[interval(score(a,'key_edit_success',d)) for d in (0,128,256)]])+' |')
    lines+=['','将证据推远 128、256 个词元时，真族 Q/O 相对真族末层读出在稀有题关键双对上的配对差依次为 '+
            interval(effect('oracle','readout','key_edit_success',128),signed=True)+'、'+interval(effect('oracle','readout','key_edit_success',256),signed=True)+
            ' 个百分点。在 +256 词元处，真族 Q/O 相对共享 Q/O 的差为 '+interval(effect('oracle','shared','key_edit_success',256),signed=True)+
            ' 个百分点，相对匹配真族负载随机 Q/O 的差为 '+interval(effect('oracle','random_oracle','key_edit_success',256),signed=True)+' 个百分点。']
    assign=match(rout,arm='gate',control='',metric='high_to_rare_rule_assignment')
    pair=match(rout,arm='gate',control='',metric='same_minus_different')
    rc=match(rout,arm='gate',control='random_gate',metric='same_minus_different')
    lines+=['','在高频测试问法上把四个叶与四个规则族作一一对应，再将该对应固定到稀有测试问法。自动门控的稀有族匹配率为 '+interval(assign)+'%。同族高频和稀有样本进同一叶的概率减去异族基线为 '+interval(pair,signed=True)+' 个百分点，相对同负载随机的配对差为 '+interval(rc,signed=True)+' 个百分点。','',
        '| 种子 | 叶 0 | 叶 1 | 叶 2 | 叶 3 | 有效叶数 |','|---:|---:|---:|---:|---:|---:|']
    loads=table('routing_loads.csv')
    for s in SEEDS:
        load=match(loads,seed=s,arm='gate',scope='all')
        lines.append('| '+' | '.join([str(s),*[percent(load[f'leaf_{i}']) for i in range(4)],f"{float(load['effective_leaves']):.2f}"])+' |')
    collapses=[s for s in SEEDS if max(float(match(loads,seed=s,arm='gate',scope='all')[f'leaf_{i}']) for i in range(4))==1]
    lines+=['','训练期间采用退火分布抽样，测试期间确定性选择概率最大的叶。训练阶段四叶的实际样本数分别如下。','',
            '| 种子 | 全 12,800 题分配（叶 0／1／2／3） | 最后 50 步的 1,600 道分配 |','|---:|---|---|']
    for s in SEEDS:
        with np.load(OUT/f'experts_{s}'/'training_routes.npz') as raw:
            rr=raw['gate'];n=np.bincount(rr.ravel(),minlength=4);tail=np.bincount(rr[-50:].ravel(),minlength=4)
        lines.append('| '+str(s)+' | '+'／'.join(map(str,n))+' | '+'／'.join(map(str,tail))+' |')
    if collapses:
        lines+=['',f'{len(collapses)}/3 个种子的确定性门控将全部 4,096 道测试原题交给单一叶。训练中的抽样负载分散，部署时的逐题专家选择坍缩。'
                '同负载随机在这些原题上也只激活一叶，两组的预测差仍可来自训练期间分组不同而学到的权重。'
                '本实现每题执行一叶，在训练时从随温度变尖的分布抽样，任务梯度经所选叶的软概率回到门控。该结果只检验这一门控与本轮共同课程。']
    lines+=['','负载基于 4,096 道原题。有效叶数等于分配熵的指数，范围 1–4；不同种子的叶编号可互换。','',
        '## Wikipedia 与数值核查','',
        '冻结底座、课程和所有专家重放同一批 Wikipedia 的 72 段文字，各段评分 192 个词元，覆盖九个细域。自动门控按当前前缀选叶。Wikipedia 缺少合成族标签，真族训练的两个模型以同种子学到的 8 维门控分配叶，另报告强制只用各叶的 NLL 范围。随机控制在相同时间列跨文档置换门控叶号，逐列严格匹配负载；wikipedia.csv 同时给出按合成训练先验独立随机选叶的结果。','',
        '| 组别 | 绝对 NLL | 相对原始模型 ΔNLL | 相对共同课程 ΔNLL |','|---|---:|---:|---:|']
    for a in ('frozen_native',*NAMES):
        lines.append('| '+' | '.join([NAMES.get(a,'原始冻结 Qwen'),interval(wi(a,''),1,3),interval(wi(a),1,3,True),interval(wi(a,'course'),1,3,True)])+' |')
    for a in ('readout','oracle'):
        forced=[float(wi(a+'_forced'+str(i),'')['mean']) for i in range(4)]
        lines.append('\n'+NAMES[a]+' 固定叶 0、1、2、3 的 NLL 依次为 '+ '、'.join(f'{x:.3f}' for x in forced)+' nat/词元。')
    total=sum(int(row['n']) for row in fp);drift=sum(int(row['fp32_rank_mismatches']) for row in fp)
    if drift:
        for tie in table('fp32_ties.csv'):
            lines+=['',f"两种 FP32 求和次序的四选差异发生于种子 {tie['seed']}、{NAMES[tie['arm']]}、距离 +{tie['distance']} 的 {tie['variant']} 视图，行 {tie['row_id']}、频次 {tie['frequency']} 档。完整词表投影前两名的 logit 差为 {float(tie['margin']):.3g}。主评测使用完整投影。"]
    lines+=['',f"数值复核覆盖 {total:,} 次模型组、测试视图和题目的组合。该批最后隐状态先做完整词表 FP32 投影，再用四个候选的 FP32 逐项点积复核；四选最优词分歧 {drift:,} 次，最大候选 logit 绝对差 {max(float(v['max_contender_delta']) for v in fp):.3g}。",'',
           '## 稀有 70% 的观察刻度','',
           '此表为第二阶段固定验证子集四个稀有外壳合计 64 题。每 50 步记录，表内为首次观测达到阈值的适配输入词元数，括号内为连续第二次达标时的输入词元数。0 表示共同课程在适配启动前已达标；未达表示截至 400 步右删失。完整累积含课程词元计数见 threshold70.csv。','',
           '| 组别 | 种子 17 | 种子 29 | 种子 43 |','|---|---:|---:|---:|']
    for a in NAMES:
        cells=[]
        for s in SEEDS:
            h=match(hit,arm=a,seed=s);single=h['input_tokens'];double=h['sustained_second_input_tokens']
            cells.append((f'{int(single):,}' if single else '未达')+' ('+(f'{int(double):,}' if double else '未达')+')')
        lines.append('| '+' | '.join([NAMES[a],*cells])+' |')
    init_over=sum(match(hit,arm='course',seed=s)['first_observed_step']=='0' for s in SEEDS)
    if init_over:
        lines+=['',f'{init_over}/3 个种子的共同课程检查点在专家适配第 0 步已达到稀有 70%。这些种子没有可辨认的专家过线加速倍数。关键编辑双对、距离外推和保留损失仍能区分各组。']
    lines+=['','所有区间用 1,000 次有放回抽样，各组在每次抽样中共享模型种子和规则族索引，每个规则族内保持原题、关键修改、无关修改以及距离视图配对。Wikipedia 改用九个细域，原始词元始终配对。跨新领域的外推范围受四个实体检索族限制。','',
        '逐题原文与概率见 [八题核查](qwen_cases_cn.md)。逐项配对差见 [paired_differences.csv](paired_differences.csv)。泛化损失见 [wikipedia.csv](wikipedia.csv)。路由统计见 [routes.csv](routes.csv)。图示见 [Qwen 对照图](../fig4_qwen_transfer_distance.png)。']
    (OUT/'qwen_summary_cn.md').write_text('\n'.join(lines)+'\n')
    cases()


if __name__=='__main__':main()
