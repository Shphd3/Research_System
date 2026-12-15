"""Assemble matched probe and clustering contrasts, with readable running examples."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from reasoning_probes import OUT, BOB_ID

def interval(values):
    x=np.asarray(values);rng=np.random.default_rng(120107)
    means=[x[rng.integers(len(x),size=len(x))].mean() for _ in range(1000)]
    return float(x.mean()),*np.quantile(means,[.025,.975])
def pretty(x):return f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"

def trace_figure(ckpts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.6),layout='constrained')
    colors={'head':'#315b84','tail':'#d06d36'}
    for ax,panel in zip(axes,['weather','lookup']):
        slots=[];ticks=[]; offset=0
        for tag in ckpts:
            file=OUT/tag/'first_position_read.csv'
            if not file.exists():continue
            f=pd.read_csv(file);f=f[f.panel==panel]
            for feature,title in [('first_mass','First token'),('evidence_mass','Evidence')]:
                ticks.append(offset);slots.append(title+'\n'+tag)
                for dx,branch in [(-.17,'head'),(.17,'tail')]:
                    v=f.loc[f.branch==branch,feature];mu,lo,hi=interval(v);mp=100*mu
                    ax.bar(offset+dx,mp,.3,color=colors[branch],label=branch.capitalize() if offset==0 else None)
                    ax.errorbar(offset+dx,mp,yerr=[[max(0,mp-100*lo)],[max(0,100*hi-mp)]],fmt='none',ecolor='black',lw=1,capsize=2)
                offset+=1
        ax.set_xticks(ticks,slots);ax.set_ylim(0,100);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_title('Weather decision (32 prefixes)' if panel=='weather' else 'Two-hop lookup (512 prefixes)')
    axes[0].set_ylabel('Mean attention mass (%)');axes[1].legend(frameon=False)
    fig.savefig(OUT/'first_vs_evidence.png',dpi=300);fig.savefig(OUT/'first_vs_evidence.pdf');plt.close(fig)

def present():
    ckpts=['C0']+(['C500'] if (OUT/'C500/clusters/selectivity.csv').exists() else [])
    lines=['# 从查表到带伞，谱后支能否按规则分组','',
    '同一套问题分别测三个环节。问题最后一个词元的查询决定对前提分配多少注意力。注意力乘该处的值，再乘共享输出投影，得到该片段对残差流的写入。把这个写入从另一个版本移植过来后，再测答案是否改变。三个环节都在 L13（从 0 计数）记录。','',
    '## 两跳查表上的规则分群','',
    '用训练集前 4,096 个前缀，在答案出现前拟合四中心，测 1,024 个独立三元组（共 3,072 道测试题）。每组三道题答案相同。该控制意味着同族题的终点也相同；若以后观察到正差，还需排除仅按终点分组。第二道使用同族不同组合，两个查询表名都变了。第三道改用另一族，保留同一首站名。两个比较对象的词元数一致。跨模板检验把比较对象的表格顺序翻转，并把末尾的简写改写为自然语言查询。训练和中心拟合只看短模板。区间对互不重用题面的三元组配对重抽 1,000 次。','',
    '| 检查点、跨模板 | 同族同簇 | 异族词面近、同簇 | 差值及 95% 区间（百分点） |','|---|---:|---:|---:|']
    trace_figure(ckpts)
    cluster=[];prob_rows=[];effect_rows=[];quality=[]
    display={'tail':'后支写入','front':'前支写入','whole':'双路写入之和','sparse':'后支 TopK 编码','lexical':'仅词元计数'}
    for tag in ckpts:
        cs=pd.read_csv(OUT/tag/'clusters/selectivity.csv')
        for _,row in cs.iterrows():
            cluster.append(dict(checkpoint=tag,**row.to_dict()))
            if row['view'] in display and row.paired_templates=='base_to_changed':
                lines.append(f"| {tag} {display[row['view']]} | {row.same_rule:.2%} | {row.different_rule_close_words:.2%} | {100*row.gap:+.2f} [{100*row.lo:+.2f}, {100*row.hi:+.2f}] |")
        r=pd.read_csv(OUT/tag/'clusters/reconstruction.csv')
        for _,row in r.iterrows():quality.append(dict(checkpoint=tag,**row.to_dict()))
    fixed_file=OUT/'C500/clusters/frozen_centers.csv'
    if fixed_file.is_file():
        fixed=pd.read_csv(fixed_file).set_index('view')
        lines.extend(['','各检查点先各自在自己的训练前缀上拟合中心。另将零步的分组中心、字典、均值和尺度全部冻结，直接读取第 500 步的写入。这样可以区分同一步内的分组可读性和旧路由能否跨训练继续工作。','',
                      '| 固定零步分组中心，测第 500 步 | 同族同簇 | 异族词面近、同簇 | 差值及 95% 区间（百分点） | 测试原题留在原组 |','|---|---:|---:|---:|---:|'])
        for name in ('tail','sparse'):
            a=fixed.loc[name]
            lines.append(f'| {display[name]} | {a.same_rule:.2%} | {a.different_rule_close_words:.2%} | {100*a.gap:+.2f} [{100*a.lo:+.2f}, {100*a.hi:+.2f}] | {a.unchanged_base_fraction:.2%} |')
        lines.extend(['','[中心固定后的预测及组负载](C500/clusters/frozen_centers.csv) · [检查点、字典权重、归一化、坐标和题目匹配核验](C500/clusters/coordinate_check.json)'])
    lines.extend(['','## 哪一支实际看首词、哪一支看证据','',
    '在 32 个原始天气情境和每组合 32 道共 512 道查表测试题上，固定决策位置，对 16 个查询头求平均。天气前缀首词为 Rule，查表题首词是一个表名，均无显式 BOS。天气证据取目的地的单个天气词，查表证据取两次实际读到的两个数字。下表同时给出注意力质量和先对证据的值加权再经输出投影所得的向量范数。','',
    '| 检查点 | 题组 | 分支 | 首词注意力 | 证据注意力 | 首词写入范数 | 证据写入范数 |','|---|---|---|---:|---:|---:|---:|'])
    for tag in ckpts:
        f=OUT/tag/'first_position_summary.csv'
        if f.exists():
            for _,r in pd.read_csv(f).iterrows():
                lines.append(f"| {tag} | {r.panel} | {r.branch} | {100*r.first_mass:.2f}% | {100*r.evidence_mass:.4f}% | {r.first_write_l2:.4f} | {r.evidence_write_l2:.5f} |")
    comp=[]
    for arm in ['A','B','C','D']:
        file=OUT/(arm+'0')/'first_position_summary.csv'
        if file.exists():
            frame=pd.read_csv(file)
            for _,row in frame.iterrows():comp.append(dict(arm=arm,**row.to_dict()))
    if comp:
        pd.DataFrame(comp).to_csv(OUT/'first_position_zero_arm_comparison.csv',index=False)
        lines.append('原谱拆分 B 和打平谱 C 可直接比较。在天气情境上，B 后支和 C 后支有 31.44%、67.30% 的权重落在首词；查表相应为 33.44%、56.47%。[所有零步结构的逐支对照](first_position_zero_arm_comparison.csv)')
    lines.append('C0 的原始天气例里显式重构整支写入与前向原生写入的相对误差为前支 0.29%、后支 0.26%。注意力归一化的最大误差低于2 × 10⁻⁷。看到首词可以有用，其分配比例本身无法判断该位置带来的信息；这些数字直接检验的是按奇异值大小指定语言学功能的假设。')
    lines.extend(['','## 一个可核对的天气决定','',
    '东区走露天路，西区走连廊。Lin 去东区。两地的记录分别为“东区下雨、灰包”和“西区天晴、灰包”。规则规定目的地下雨且走露天路时领取雨伞。原题 L 表示领取，M 表示放弃。交换天气会翻转正确答案，改包的颜色则保持 L；改去西区也会翻转答案。32 个原题完全交叉路线、天气相对目的地的条件和编码，应用合取条件后 8 题领取、24 题放弃；交换编码使原题 L/M 各 16 题。关键天气与同行包色都是一个词元，在每种排列里与作答位置相距的差均为 2 个词元。表中固定跟踪原候选 L，所有概率都只对两个候选归一化。','',
    '| 模型、零基层号 L13 | 原题 L | 交换天气 L | 改包色 L | 改目的地 L |','|---|---:|---:|---:|---:|'])
    for tag in ['A0_fp32','A500_fp32']+[s+'_fp32' for s in ckpts]:
        sf=OUT/tag/'probe_scores.csv'
        if not sf.exists():continue
        df=pd.read_csv(sf);ex=df[(df.id=='weather-00') & (df.probe=='decision')].set_index('variant')
        lines.append(f"| {tag} | "+" | ".join(f'{ex.loc[v,"p0"]:.2%}' for v in ['original','weather','irrelevant','destination'])+' |')
        for _,row in ex.iterrows():prob_rows.append(dict(checkpoint=tag,**row.to_dict()))
    lines.extend(['','在全部 32 个天气原题上，三个独立探问固定看作答前同一位置。目的地与天气各有两个候选；按逻辑，8 题应领伞、24 题应放弃，编码 L/M 在故事间对调。如果总是执行“放弃”，最终决定可答对 24/32。','',
                  '| 检查点 | 目的地答对 | 天气答对 | 未给中间步的决定答对 | 给正确前两步后的决定答对 |','|---|---:|---:|---:|---:|'])
    for tag in ['A0_fp32','A500_fp32']+[s+'_fp32' for s in ckpts]:
        f=OUT/tag/'probe_scores.csv'
        if not f.is_file():
            continue
        frame=pd.read_csv(f)
        work=frame[(frame.id.str.startswith('weather-')) & (frame.variant=='original')].groupby('probe').correct.agg(['sum','count'])
        lines.append('| '+tag+' | '+' | '.join(f'{int(work.loc[probe,"sum"])}/{int(work.loc[probe,"count"])}' for probe in ('destination','weather','decision','guided_decision'))+' |')
    lines.extend(['', '以下效应只计天气交换确实改变领取决定的 16 种情境。A0 移植原单路整层注意力写入，C 系列移植谱后支写入；均从原题移植到天气已交换的题中，计算原答案相对另一答案的对数赔率增量。随机向量与真实改变量等范数且正交。完整题面差值用同一方向跟踪原答案。','',
    '| 模型 | 原题减交换天气（nat） | 真实减随机补丁，均值和 95% 区间（nat） |','|---|---:|---:|'])
    for tag in ['A0_fp32','A500_fp32']+[s+'_fp32' for s in ckpts]:
        folder=OUT/tag
        if not (folder/'tail_patch.csv').exists():continue
        patch=pd.read_csv(folder/'tail_patch.csv');d=patch[(patch.id.str.startswith('weather-')) & patch.logic_flips]
        for side in ['weather','original']:
            x=d[d.receiver==side];wide=x.pivot(index='id',columns='method',values='delta')
            a=interval(wide.tail_exchange-wide.equal_norm_orthogonal);c=interval(wide.tail_exchange-wide.irrelevant_delta)
            full=x.groupby('id').donor_full_margin_delta.first().mean()
            effect_rows.append(dict(checkpoint=tag,receiver=side,n=len(wide),donor_full=full,real=wide.tail_exchange.mean(),equal_norm=wide.equal_norm_orthogonal.mean(),irrelevant=wide.irrelevant_delta.mean(),excess=a[0],ci95_lo=a[1],ci95_hi=a[2],excess_vs_irrelevant=c[0],ctrl_ci95_lo=c[1],ctrl_ci95_hi=c[2]))
            if side=='weather':lines.append(f'| {tag} | {full:+.4f} | {pretty(a)} |')
    lines.extend(['','每个检查点保存三个独立探问（目的地、当地天气、最终领取决定）及给出正确前序步骤后再问天气、领取的两个探问。它们测量作答前对题面或已提供步骤的利用。这里没有生成模型自己的推理过程。16 种情境的区间只描述这一构造面板。','',
    '## Bob 的真实证明','',
    '原文首行 “The Bob has the following two properties: kind, calm.” 规则依次由 kind 推出 blue，由 kind 和 blue 推出 smart，再由 smart 推到 cold、red、quiet。问题问 Bob 是否 quiet，候选为 Yes 和 No。必要属性 kind 改为 silver 会切断证明；无关属性 calm 改为 mild 保留证明。原题、翻转版、无关版均直接读取 Round 3 归档，词元编号及每条规则的区间存于各检查点的 input_tokens.jsonl。','',
    '| 模型 | 原题 P(Yes) | kind→silver | calm→mild |','|---|---:|---:|---:|'])
    for tag in ['A0_fp32','A500_fp32']+[s+'_fp32' for s in ckpts]:
        if not (OUT/tag/'probe_scores.csv').exists():continue
        d=pd.read_csv(OUT/tag/'probe_scores.csv');e=d[(d.id==BOB_ID)&(d.probe=='decision')].set_index('variant')
        lines.append(f'| {tag} | '+ ' | '.join(f'{e.loc[v,"p0"]:.2%}' for v in ['original','weather','irrelevant'])+' |')
    lines.extend(['','本轮表内使用 FP32 单独前向，另存 BF16 条件供训练口径核对。Round 3 案例本的 40.73%、37.75%、34.86% 属于该轮存档的推理实现与精度。当前 FP32 原模型中无关改写的影响仍大于关键改写。','',
    '## 字典怎样解释，以及能迁移到哪里','',
    '预先检验的 A22 是跨层联编码，E16 在末层，Qwen-Scope 的 2B 字典针对另一模型的块后残差。为直接读出本次 L13 双路注意力的后支写入，我们在固定 C 零步的 4,096 个训练前缀上拟合 2,048 个字典方向，每个样本保留 ReLU 后最大的 16 个激活，两个检查点共用该字典和归一化。词元、答案与规则标签都没有进入字典损失。','',
    '| 检查点 | 面板 | 残差平方和 / 面板中心化平方和 | 平均非零系数 |','|---|---|---:|---:|'])
    for row in quality:
        lines.append(f"| {row['checkpoint']} | {row['panel']} | {row['residual_over_centered_variance']:.2%} | {row['mean_nonzero']:.1f} |")
    lines.extend(['','同模板测试和新模板测试使用相同的题。在陌生模板或天气/Bob 上，残差超过当前面板方差表示该字典比直接预测面板均值的重建误差更大。此时可以查看激活图作为接口诊断，规则或自然语言语义的判决需要回到原向量、同距读入和行为干预。原模型首位高能量的独立实验已记录在 [R4 首位报告](../../1130_long_range_reasoning/round4_first_token_mechanism/first_token_report.md)。该报告在原 0.6B L13 残差中比较了 30 个普通词的首、次位投影；这里观测的网络接口是注意力后支写回。','',
    '## 数据、读图与个案索引',''])
    for tag in ckpts:
        lines.extend([f'- {tag} 的[探问与前提注意力图]({tag}/weather_reads.png)、[固定 SAE 特征图]({tag}/clusters/weather_sae.png)、[原始向量对照]({tag}/weather_writes.png)、[逐片段词元数、注意力及写入范数]({tag}/span_attention.csv)、[组内实例]({tag}/clusters/examples.jsonl)。'])
    lines.append('- [首位置和真实证据的分支对照图](first_vs_evidence.png)。')
    lines.append('- [查表数据与真实测试题](../data/data_audit.md) · [合流率与区间](cluster_results.csv) · [全部双向干预差值](paired_patch_summary.csv)。')
    if 'C500' in ckpts and fixed_file.is_file():
        clusters=pd.DataFrame(cluster)
        m=clusters[(clusters.view=='tail')&(clusters.paired_templates=='base_to_changed')].set_index('checkpoint')
        reconstruction=pd.DataFrame(quality)
        q=reconstruction[reconstruction.panel=='test'].set_index('checkpoint')
        post=pd.read_csv(OUT/'C500/first_position_summary.csv')
        lookup=post[(post.panel=='lookup')&(post.branch=='tail')].iloc[0]
        fixed_sparse=fixed.loc['sparse']
        largest=max(json.loads(fixed_sparse.alternate_group_sizes))
        lines[2:2]=[f"**L13 谱后支在这组题上还不能稳定识别可共享的规则。** 1,024 个跨模板对照中，同规则相对词面接近的异规则，其同簇率在初始时相差 {100*m.loc['C0','gap']:+.2f} 个百分点，训练 500 步后相差 {100*m.loc['C500','gap']:+.2f} 个百分点，两个区间均跨零。","",
                    f"旧字典需要重新校准。固定零步字典时，同模板测试的重建残差从该面板方差的 {q.loc['C0','residual_over_centered_variance']:.2%} 升到第 500 步的 {q.loc['C500','residual_over_centered_variance']:.2f} 倍。连旧簇中心也固定后，换模板的 3,072 道题有 {largest:,} 道被归入同一簇。训后查表题的后支平均仍将 {lookup.first_mass:.2%} 的注意力放在首个表名，{lookup.evidence_mass:.2%} 放在两次真正要查的数字上。这些观测支持在训练路由中保留真实规则、负载匹配随机与激活分组的独立比较。",""]
    (OUT/'reasoning_report.md').write_text('\n'.join(lines)+'\n')
    pd.DataFrame(cluster).to_csv(OUT/'cluster_results.csv',index=False);pd.DataFrame(effect_rows).to_csv(OUT/'paired_patch_summary.csv',index=False)
if __name__=='__main__':present()
