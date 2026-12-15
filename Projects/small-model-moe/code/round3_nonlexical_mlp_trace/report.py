from analysis import *
def report():
    raw=frame('case_metrics');main=frame('bootstrap_metrics');fp=frame('matched_precision_summary')
    rs=frame('matched_rescue_summary');rr=frame('matched_rescue_raw');pr=frame('matched_precision_patches')
    loc=frame('localization')
    old=pd.read_csv(OLD/'joint_head_bootstrap.csv');h=frame('head_assignments');rob=frame('robustness')
    def sel(table,**args):
        z=table
        for k,v in args.items():z=z[z[k]==v]
        return z.iloc[0]
    def fmt(v,pct=False):
        if not np.isfinite(v.estimate):return '不可估（0 题）'
        s=100 if pct else 1;dp=1 if pct else 3
        return f'{s*v.estimate:.{dp}f} [{s*v.ci_low:.{dp}f}, {s*v.ci_high:.{dp}f}]'
    def met(m,src,k,g='wrong'):return sel(main,model=m,corpus=src,metric=k,group=g)
    def prec(m,src,k):return sel(fp,model=m,corpus=src,metric=k,group='screened_errors')
    names={'qwen06':'0.6B','qwen35':'2B'}
    lines=['# Round 3 · 无词面重合的前提传递与下游救回','',
        '去掉直接抄词后，旧 8 头在达门槛错题上的恢复率为 0.6B **44.4%**（14 题）和 2B **83.9%**（7 题），0.6B 的 OV 前 30% 恢复 **26.0%**，整头传递能跨词面，谱相对随机的优势对读出精度敏感。',
        '新错题的原金标读出在 0.6B 的 **L25 Attention** 和 2B 的 **L18 MLP** 降幅最大，定向补丁各救回 **0/30**，随机分别为 **2/30、0/30**，而历史原题的 2B L19 Attention 达到 **8/23 对 2/23**。',
        'OpenThoughts 的 30 道自然决策真错题仍缺少足够大的、可重复的约束翻转信号，下一步优先验证跨层前提传递与答案读出的因果配合，头内谱微调、按头路由和跨层架构改造均暂缓。','',
        '## 1 · 旧头是否依赖答案里的同一个词','',
        '所有恢复率均以原答案方向固定，双向移植的平均转移量除以全题翻转量。只有全题绝对变化达到 0.25 nat 才进入比例分母；负恢复表示沿相反方向移动，超过 100% 表示局部补丁过冲。表中区间为按题族整组抽取 1,000 次的配对 95% 区间。各项原始概率、转移量和分母资格均可逐题查验。','',
        '| 模型 | R2 旧头，全体／仅错题 | R3 旧头，全体／仅错题 | R3 同层随机，仅错题 | R3 跨题族新头，仅错题 | 新旧全样本 Top-8 Jaccard |',
        '|---|---|---|---|---|---|']
    for m,name in names.items():
        history=[sel(old,model=m,group=g,metric='core_recovery') for g in ('all','wrong')]
        orig=' ／ '.join(f"{q['mean']*100:.1f}%（{q.n}）" for q in history)
        allv,err=met(m,'proof','old','all'),met(m,'proof','old')
        jac=sel(h,model=m,fold='all').jaccard
        lines.append(f"| {name} | {orig} | {allv.estimate*100:.1f}%（{int(allv.n)}）／ {fmt(err,True)}%（{int(err.n)}） | {fmt(met(m,'proof','oldrand'),True)}% | {fmt(met(m,'proof','new'),True)}% | {jac:.3f} |")
    lines+=['','R2 源文件证实，23 个原错位中有 22 个编辑前后的词分别出现在两候选末尾。98.1%／107.3% 对应历史错题与正参照合并后的合格样本。两轮错题在两边都通过分母门槛的共同题族每个模型仅 1 个，跨轮降幅是面板对照量，无法据此单独识别去掉词面重合的因果效应。','',
        '**0.6B** 的旧头高于随机 26.1 个百分点 [11.2, 39.7]，其恢复率处于预登记的中间区。**2B** 的旧头在 7 道合格错题上均来自间接桥接 B 型，跨词词项传递得到支持。A 型真假判决在 2B 没有合格错题，在 0.6B 只有 3 道，旧头恢复 16.7%。无词面重合排除了直接搬运答案词，模型仍可能借助新增桥接词或模板线索。','',
        '**谱切片。** 在 R2 全体合格样本上，0.6B 的 OV 前 30% 相对同维等能量随机方向多恢复 17.1 个百分点。R3 错题的谱／随机为 26.0%／20.2%，配对差为 **+5.8 个百分点 [−9.2, 17.4]**。独立精度复核见下表。','',
        '| 模型 | 旧 Top-8（层/头，零起算） | 无重合面板新 Top-8（层/头） |',
        '|---|---|---|']
    for m,name in names.items():
        ha=sel(h,model=m,fold='all')
        labs=lambda s:'、'.join(f'{l}/{j}' for l,j in json.loads(s))
        lines.append(f'| {name} | {labs(ha.old)} | {labs(ha.new)} |')
    lines+=['','上表头位用于跨语料复现。ProofWriter 自身的联合补丁在其余题族选头，每道题都有独立的头名单。0.6B 扫描 28 层共 448 个注意力头，2B 扫描 6 个全注意力层共 48 个头，另对其 18 个线性混合层做整块补丁。','',
        '## 2 · 原金标在哪里掉下去，补丁能否改变答案','',
        '新面板中两个模型均有 28/30 个错位在至少一个较早层给原金标正读数，最后落到负值。两模型原金标平均读出的最大下游下降分别为 L25 的 −1.95 nat 与 L18 的 −2.76 nat。同层固定最终归一化尺度的最大负写入分别来自 Attention（−1.33 nat）与 MLP（−0.99 nat）。分别扣除翻转题读数后，前提差异本身的最大下游下降移至 L15 和 L14，幅度仅 −0.11、−0.09 nat。原答案偏好的下降与远端前提信号的丧失是两个不同测量。','',
        '| 错题组 | 模型 | 其他题族选出的模块 | 定向／随机救回 | 配对救回率差，百分点 [95% CI] | 定向平均金标增量，nat [95% CI] |',
        '|---|---|---|---:|---:|---:|']
    for src,label in [('proof','无重合'),('history','历史原题'),('natural','自然')]:
        for m,name in names.items():
            v=raw[(raw.model==m)&(raw.corpus==src)&raw.actual_wrong];n=len(v)
            lines.append(f"| {label} | {name} | L{int(v.layer.mode().iloc[0])} {v.module.mode().iloc[0]} | {int(v.rescue_flip.sum())}/{n} ／ {int(v.sham_flip.sum())}/{n} | {fmt(met(m,src,'flip_vs_random'),True)} | {fmt(met(m,src,'rescue_gain'))} |")
    lines+=['','在其他题族比较错／对组金标直接写入，选择下游差异最大的模块，再从异族正参照中按进入该层时的残差相似度选供体。补丁只用决策位置的模块输出；选择供体不读取测试金标。比较方向与逐 token 正交、等能量的随机方向。逐层机制扫描另在全部非首位置双向置换同一模块，配全序列等能量随机对照。旧题的标签按整个候选序列计分，层读出针对首个分歧 token。','',
        '历史 2B 上真实翻转显著胜过随机；其定向平均金标增量的区间跨零。历史两模型原金标最大的下游下降都在 L19。新错题中两模型均有可定位的负写入，但移植正参照后没有救回，故目前只能定位与失败相伴的模块，不能归因于一个可单独修复的下游瓶颈。','',
        '## 3 · 自然长链能否复用这些头','',
        '从本地 OpenThoughts 编程分片取原题、原模型推理的连续开头和发布者标注的测试实例。向模型呈现一个实例、原题和推理前缀，在 Yes／No 关键分支处截断。每个翻转实例和无关实例都在发布的测试答案中找到，逐字段比较、原始行号和标签随案例归档。这里测得的是带原推理前缀的实例决策错误，自由生成轨迹中首次走错的步骤仍待定位。','',
        '最终 30 道来自 30 道不同原题，Yes／No 各 15 道。初筛两模型分别错 15、30 道，15 道共同错；双向补丁批次中 2B 有 1 道打平，因此严格错题为 15、29 道，14 道共同错。该临界题在 0.6B 上仍为错题。原生 BF16 比例分母为 0、3，2B 旧头在这 3 题的名义恢复为 75.0%，锁定 L18 MLP 为 33.3%。0.6B 下游干预平均改善 0.358 nat，仍为 0/15 道翻转；2B 的 5/29 对 3/29 也未给出严格为正的配对区间。','',
        '## 4 · 精度、对照与可识别范围','',
        '主表沿用 R2 的 BF16 输出口径。2B 的 30 道新错题中，三条件初筛有 6 道达到门槛，双向重放为 7 道；无操作补丁在该组的最大原题波动为 0.1875 nat。因此另行固定供体、原题与干预批次宽度，使用同一冻结的 BF16 隐态和权重，以 FP32 计算两个分支的读出。以下区间重新按题族重抽样，分母依该复核独立确定。','',
        '| 错题组 | 模型 | 完全同批 FP32 旧头恢复率 | 旧头相对随机，百分点 | OV 前 30% 相对随机，百分点 |',
        '|---|---|---|---|---|']
    for src,lab in [('proof','无重合'),('natural','自然')]:
        for m,name in names.items():
            v=prec(m,src,'old')
            lines.append(f"| {lab} | {name} | {fmt(v,True)}（n={int(v.n)}） | {fmt(prec(m,src,'old_excess'),True)} | {fmt(prec(m,src,'ov_excess'),True) if m=='qwen06' else '未设此检验'} |")
    lines+=['','0.6B 的同批 FP32 复核支持条件性的谱优势，原生与高精度分析分别有 14、10 道合格错题。本轮的谱切片实验测量前提传递；谱增益能否救回无重合题仍待检验。自然面板的远端修改超过 180 token，两台模型在完全同批 FP32 读出下均无一条错题达到比例门槛。30 道题提供了可核查的错误，跨语料的恢复率仍不可估。','',
        '| 同批次救回复核 | 0.6B 定向／随机 | 2B 定向／随机 |',
        '|---|---|---|']
    for src,lab in [('proof','无重合'),('history','历史'),('natural','自然')]:
        vals=[]
        for m in BASE:
            v=rr[(rr.model==m)&(rr.corpus==src)&rr.wrong]
            vals.append(f"{int(v.rescued.sum())}/{len(v)} ／ {int(v.random_rescued.sum())}/{len(v)}")
        lines.append('| '+lab+' | '+' | '.join(vals)+' |')
    lines+=['','## 数据、审计与后续选择','',
        'ProofWriter 采用 A 型可推导性判决 18 道、B 型间接桥接 42 道，深度 2／3／5 分别为 14／22／24 道。原留出 9 道、原发现 16 道、从同一发布测试集扩展 35 道。60 道覆盖 50 个题族，错误和正参照各 30 道，互不复用原题，配对同深度、同题型，前提距离相差 0–2 token。A 型的 No 表示不能由给定理论推出；B 型的替代支路是明确添加并验证的同深度规则链。新三元组在两种分词器下均为等宽、同格式、非首位置编辑，真／无关编辑距答案的差均 ≤2 token；90/90 通过大小写与英文词干审计。自然对照的“无关”由该实例的发布金标保持不变来界定。','',
        '两模型在新面板正参照上的原生敏感度中位数均为零，依 R2 操作规则，0.6B 的 Type I／II 为 14／16，2B 为 12／18。阈值退化后，Type I 只表示真编辑比无关编辑引起更大的答案变化，不能据此诊断模型内部发生了哪类错误。','',
        '样本是按模型错误筛选的，上述救回率适用于这些错题。每次重抽以题族为单位，组内方法共用同一重抽，区间没有跨层或跨头的全局多重比较校正。R2 归档提供头名单和谱补丁读数；其 OV 方向矩阵由归档算法与冻结权重重建，本轮保存矩阵和 SHA256。','',
        '| 判决问题 | 认识更新 | 对架构选择的影响 |','|---|---|---|',
        '| 纯词项搬运 | 两模型都能在无答案词重合时传递部分翻转；2B 在少量 B 型上保留更高。抽象关系计算的位置仍未识别。 | 暂缓按头分组路由；先在同一逻辑题、同一回答形式内随机置换答案词，拆开词面和关系。 |',
        '| 单一下游瓶颈 | 原金标偏好在特定深层下降，历史 2B 有可救性，新无重合错题没有优于随机的救回。 | 优先做跨层联合补丁的冻结诊断，区分上游提供的信息与下游使用信息的方式。 |',
        '| 自然迁移 | 自然错题面板已修复；稳健的远端因果响应仍稀少，跨语料电路复用存疑。 | 先以逻辑可核验且前提翻转确实影响输出的异族题做发现，再在独立自然题上估计发生率与救回。 |','',
        '[9 个逐题案例](round3_casebook.md) · [逐题主指标](case_metrics.csv) · [联合补丁原始双向输出](joint_patches.csv) · [配对置信区间](bootstrap_metrics.csv) · [严格精度复核](matched_precision_summary.csv) · [同批救回复核](matched_rescue_summary.csv) · [逐层双向补丁](module_patches.csv) · [逐层读出](layer_trajectories.csv) · [逐头补丁](head_patches.csv) · [词面和距离审计](lexical_audit.json) · [输入校验和](input_sha256.json)','',
        '[图 1 · 双模型旧头与新头](fig1_lexical_vs_nonlexical_heads.pdf) · [图 2 · 逐层衰减与双向补丁](fig2_layerwise_attn_mlp_trace.pdf) · [图 3 · 真实救回与自然迁移](fig3_downstream_rescue_and_ot.pdf)']
    (OUT/'round3_report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()
