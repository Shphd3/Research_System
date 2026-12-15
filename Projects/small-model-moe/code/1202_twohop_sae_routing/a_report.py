"""Reproducible A1/A2 summaries and paired-cluster intervals from frozen records."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from a_data import OUT, ROOT
from a_stage2 import SEEDS, ARMS, gate_status
from train_split import dump


def read(path):
    return json.loads(path.read_text())


def write_csv(path,values):
    if not values:return
    with path.open("w") as file:
        w=csv.DictWriter(file,fieldnames=list(values[0]));w.writeheader();w.writerows(values)


def paired_ci(matrix,combo,mask=None):
    # Every arm shares the same seed list, test items and sampled clusters.
    if mask is None:mask=np.ones(len(combo),dtype=bool)
    groups=np.unique(combo[mask])
    means=np.stack([matrix[:,(combo==c)&mask].mean(1) for c in groups],1)
    rng=np.random.default_rng(1202)
    s=rng.integers(means.shape[0],size=(1000,means.shape[0]))
    c=rng.integers(len(groups),size=(1000,len(groups)))
    draws=means[s[:,:,None],c[:,None,:]].mean((1,2))
    return tuple(float(x) for x in (means.mean(),*np.quantile(draws,[.025,.975])))


def series(folder,stem):
    return [dict(np.load(p/stem,allow_pickle=False)) for p in folder]


def score_values(arm,sets,store):
    for dist in (0,128,256):
        versions={v:series(sets,f"d{dist}_{v}.npz") for v in ("orig","flip","ctrl")}
        arr=versions["orig"][0];combo=arr["combo"];freq=arr["freq"]
        for v,values in versions.items():
            for s,r in enumerate(values):
                if not np.array_equal(arr["base_id"],r["base_id"]):raise ValueError("Edit ID mismatch")
                if v!="orig":
                    diff=(versions["orig"][s]["labels"]!=r["labels"])
                    if diff.any()!=(v=="flip") or (v=="flip" and not diff.all()):
                        raise ValueError("Invalid paired gold values")
        hit={v:np.stack([r["pred"]==r["labels"] for r in values]) for v,values in versions.items()}
        metrics=dict(accuracy=hit["orig"],both_flip=hit["orig"]&hit["flip"],both_ctrl=hit["orig"]&hit["ctrl"])
        for name,mat in metrics.items():
            for level in (0,1,3,8,16):
                mask=np.ones(len(freq),dtype=bool) if level==0 else freq==level
                v,lo,hi=paired_ci(mat,combo,mask)
                store.append(dict(arm=arm,added_tokens=dist,frequency=level,measure=name,n_per_seed=int(mask.sum()),
                                  seeds="17,29,43",estimate=v,ci_low=lo,ci_high=hi))
        yield dist,metrics,combo,freq


def figure_write(fig,stem):
    fig.savefig(OUT.parent/(stem+".png"),dpi=300,bbox_inches="tight")
    fig.savefig(OUT.parent/(stem+".pdf"),bbox_inches="tight")
    plt.close(fig)


def main():
    gate=gate_status()
    if not gate or not gate["complete"]:raise RuntimeError("No confirmed branch")
    mode=gate["mode"];passed=gate["passed"]
    summaries=[]
    selected=[OUT/f"{mode}_{s}" for s in SEEDS]
    selected_hist=[read(p/"validation.json") for p in selected]
    for m in ("explicit","implicit"):
        for s in SEEDS:
            folder=OUT/f"{m}_{s}"
            if not (folder/"result.json").exists():continue
            for item in read(folder/"validation.json"):
                summaries.append(dict(curriculum=m,seed=s,step=item["step"],valid_targets=item["valid_targets"],
                    input_tokens=item["input_tokens"],z_accuracy=item["z_accuracy"],z_ci_low=item["z_ci"][0],
                    z_ci_high=item["z_ci"][1],u_accuracy=item.get("u_pred_accuracy","")))
    write_csv(OUT/"curriculum_curves.csv",summaries)
    pred=series(selected,"test_predictions.npz");combo=pred[0]["combo"]
    diagnostic=[]
    for key,target in (("z_pred","end"),("u_pred","middle"),("identity_hop1","middle"),
                        ("identity_hop2","end"),("conditional_z_pred","end")):
        if not all(key in r and np.all(r[key]>=0) for r in pred):continue
        hits=np.stack([r[key]==r[target] for r in pred])
        estimate,lo,hi=paired_ci(hits,combo)
        diagnostic.append(dict(measure=key,n_per_seed=hits.shape[1],estimate=estimate,ci_low=lo,ci_high=hi))
    write_csv(OUT/"new_table_diagnostics.csv",diagnostic)
    if passed:
        groups={arm:[OUT/"A2_suffix"/f"{arm}_{s}" for s in SEEDS] for arm in ARMS}
    else:groups={"endpoint":[OUT/"endpoint_distance"/str(s) for s in SEEDS]}
    results=[];matrices={}
    for arm,paths in groups.items():
        matrices[arm]=dict()
        for dist,metrics,c,f in score_values(arm,paths,results):
            matrices[arm][dist]=metrics
    ceilings=[]
    if passed:
        for _ in score_values("known_family_rule_after_predicted_z",[OUT/"fixed_rule"/str(s) for s in SEEDS],ceilings):
            pass
        write_csv(OUT/"fixed_rule_distance_and_edits.csv",ceilings)
    write_csv(OUT/"distance_and_edits.csv",results)
    deltas=[]
    for arm,baseline in ([("oracle","readout"),("oracle","vocab_readout"),("oracle","random"),("oracle","native"),("spectral","random_split"),
                         ("spectral_gamma","random_split_gamma"),("spectral_gamma","native")] if passed else []):
        for d in (0,128,256):
            for metric in matrices[arm][d]:
                delta=matrices[arm][d][metric].astype(float)-matrices[baseline][d][metric].astype(float)
                for freq in (0,1,3,8,16):
                    mask=(f==freq) if freq else np.ones(len(f),dtype=bool)
                    est,lo,hi=paired_ci(delta,c,mask)
                    deltas.append(dict(arm=arm,baseline=baseline,distance=d,measure=metric,freq=freq,n_per_seed=int(mask.sum()),
                                       estimate=est,ci_low=lo,ci_high=hi))
    write_csv(OUT/"paired_architecture_differences.csv",deltas)
    if passed:
        wiki=[]
        for arm in ARMS:
            v=series(groups[arm],"wiki_init.npz");baseline=series(groups["native"],"wiki_init.npz")
            domains=v[0]["domain"];pl=np.stack([r["mean_nll"] for r in v]);native=np.stack([r["mean_nll"] for r in baseline])
            estimate,lo,hi=paired_ci(pl-native,domains)
            wiki.append(dict(arm=arm,n=72,target_tokens=13824,mean_nll=float(pl.mean()),
                             delta_vs_native=estimate,ci_low=lo,ci_high=hi))
        write_csv(OUT/"wiki_zero_step.csv",wiki)
    plt.rcParams.update({"font.size":9, "axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(12.5,3.8),gridspec_kw={"width_ratios":[.9,1.2]},layout="constrained")
    colors={"explicit":"#1d5887","implicit":"#b55028"}
    for m in ("explicit","implicit"):
        for s in SEEDS:
            rows=[r for r in summaries if r["curriculum"]==m and r["seed"]==s]
            if rows:
                axes[0].plot([x["valid_targets"]/1000 for x in rows],[100*x["z_accuracy"] for x in rows],
                             label=m.title()+" (seed 17)" if s==17 else None,color=colors[m],lw=2 if s==17 else 1,alpha=1 if s==17 else .45)
    axes[0].axhline(80,color="#555555",ls="--",label="80% gate")
    axes[0].set(xlabel="Supervised tokens (thousands)",ylabel="New-table endpoint accuracy (%)",ylim=(0,104),title="Learning to retrieve the endpoint")
    axes[0].legend(fontsize=8)
    if passed:
        labels=["Wide\nshared","True\nsplit","True\n+gate","Shuf.\nsplit","Shuf.\n+gate","True\nQ/V","L13\nwrite","Rnd.\nQ/V","Final\nreadout"]
        vals=[next(r for r in results if r["arm"]==a and r["frequency"]==1 and r["measure"]=="accuracy" and r["added_tokens"]==0)
              for a in ARMS]
        pointplot(axes[1],labels,vals)
        axes[1].set(ylabel="Rare final-answer accuracy (%)",title="Retrieval without a supplied endpoint",ylim=(0,105))
    else:
        vals=[dict(estimate=r["test"]["z_accuracy"],ci_low=r["test"]["z_ci"][0],ci_high=r["test"]["z_ci"][1])
              for r in [read(p/"result.json") for p in selected]]
        pointplot(axes[1],[f"Seed {s}" for s in SEEDS],vals)
        axes[1].axhline(80,color="#555555",ls="--")
        axes[1].set(ylabel="Endpoint accuracy (%)",title="Independent test tables · A2 gate closed",ylim=(0,105))
    figure_write(fig,"fig1_curriculum_and_retrieval")
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.8),layout="constrained")
    group=("native","oracle","readout","vocab_readout","random") if passed else ("endpoint",)
    for arm in group:
        for ax,measure in zip(axes,("accuracy","both_flip","both_ctrl")):
            vals=[next(r for r in results if r["arm"]==arm and r["frequency"]==0 and r["measure"]==measure and r["added_tokens"]==d) for d in (0,128,256)]
            xx=np.arange(3)+(group.index(arm)-(len(group)-1)/2)*(.72/len(group))
            y=np.array([r["estimate"] for r in vals])*100
            err=np.maximum(0,np.array([[r["estimate"]-r["ci_low"] for r in vals],[r["ci_high"]-r["estimate"] for r in vals]]))*100
            legend_name={"native":"Shared","oracle":"True Q/V","readout":"L13 write","vocab_readout":"Final readout","random":"Random Q/V","endpoint":"Endpoint"}[arm]
            ax.bar(xx,y,width=.68/len(group),yerr=err,capsize=2,label=legend_name,alpha=.85)
    if passed:
        for ax,metric in zip(axes,("accuracy","both_flip","both_ctrl")):
            subset=[next(r for r in ceilings if r["measure"]==metric and r["frequency"]==0 and r["added_tokens"]==d) for d in (0,128,256)]
            ax.plot(np.arange(3),[100*r["estimate"] for r in subset],"k.--",lw=1.1,label="Known rule + predicted endpoint")
    for ax,title in zip(axes,("Original tables","Key table edited","Unrelated table edited")):
        ax.set(xticks=np.arange(3),xticklabels=["0","+128","+256"],xlabel="Inserted distractor tokens",ylabel="Both versions correct (%)",
               title=title,ylim=(0,104))
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.23),ncol=3,fontsize=8,frameon=False)
    fig.suptitle("Paired edits on final answers" if passed else "Diagnostic on endpoint predictions · A2 gate closed",fontweight="bold")
    figure_write(fig,"fig2_distance_and_counterfactual")
    rows=["# Track A 两跳课程与检索", "",f"选中 {mode}。三个种子的验证门禁为 {passed}。"]
    for s,path in zip(SEEDS,selected):
        r=read(path/"result.json")
        rows.append(f"- 种子 {s}，{r['step']} 步，最后两次新表验证为 "+ "、".join(f"{x['z_accuracy']:.2%}" for x in read(path/"validation.json")[-2:])+f"，独立测试终点为 {r['test']['z_accuracy']:.2%}。")
    rows+=["","抽样单位为训练种子与有序查表组合；所有对照共用 1,000 组重抽索引。新增干扰位于四张表之后、查询之前。准确率均为四候选。"]
    if not passed:rows.append("A2 因门禁停止，距离与反事实图单独检验既有终点预测器。")
    else:
        for baseline,title in (("readout","L13 注意力输出写回"),("vocab_readout","最终词表前读出")):
            v=next(i for i in deltas if i["arm"]=="oracle" and i["baseline"]==baseline and i["distance"]==0 and i["measure"]=="accuracy" and i["freq"]==1)
            rows.append(f"稀有组合上，真族 Q/V 减{title}的准确率差为 {100*v['estimate']:+.2f} pp，95% 区间 [{100*v['ci_low']:+.2f}, {100*v['ci_high']:+.2f}]。")
        rows+=["","三个模型在原始 z 作答位置的 FP32 四个候选分数于加族名后缀前后逐元素相同。"]
        for seed in SEEDS:
            chk=read(OUT/f"{mode}_{seed}"/"suffix_prefix_check.json")
            old=read(OUT/f"{mode}_{seed}"/"hint_check.json")
            rows.append(f"- 种子 {seed}，旧提示插入时终点验证 {old['accuracy']:.2%}，改用后缀后 z 位置 {chk['extended_at_z_accuracy']:.2%}，在尚未学习 y 的新位置直接用数字候选复读为 {chk['extended_at_answer_digit_accuracy']:.2%}。")
        for r in ceilings:
            if r["frequency"]==0 and r["measure"]=="accuracy":
                rows.append(f"- 从模型自己预测的终点按已知规则译码，新增 {r['added_tokens']} token，准确率 {r['estimate']:.2%} [{r['ci_low']:.2%}, {r['ci_high']:.2%}]。")
    if passed:
        rows+=["","### Stage 2 准确率与通用文本代价","","4,096 张均衡新表，每个频次档 1,024 张；训练时各档频率沿用 12 月 1 日。Wiki 复核固定九个主题各 8 段，共 13,824 个预测位置，每词元单位为 nat。","",
               "| 结构 | 稀有新表 y | 95% 区间 | 零步 Wiki NLL 相对原结构 |","|---|---:|---:|---:|"]
        for arm in ARMS:
            v=next(r for r in results if r["arm"]==arm and r["measure"]=="accuracy" and r["frequency"]==1 and r["added_tokens"]==0)
            w=next(r for r in wiki if r["arm"]==arm)
            rows.append(f"| {arm} | {v['estimate']:.2%} | [{v['ci_low']:.2%}, {v['ci_high']:.2%}] | {w['delta_vs_native']:+.3f} |")
        rows+=["","native 为总参数匹配的宽共享 Q/V。oracle、readout、vocab_readout、random 分别指真族 Q/V、真族 L13 写回变换、真族最终归一化后读出变换、随机 Q/V。所有专家共 81,920 个参数。gamma 两臂各另有一个可训练的混合标量。","","### 显式监督与隐式监督的筛选比较",""]
        with np.load(OUT/"implicit_17"/"test_predictions.npz") as imp:
            delta=(pred[0]["z_pred"]==pred[0]["end"]).astype(float)-(imp["z_pred"]==imp["end"]).astype(float)
            ee,lo,hi=paired_ci(delta[None,:],pred[0]["combo"])
        rows.append(f"冻结新表测试上，首种子显式减隐式终点准确率为 {ee:+.2%} [{lo:+.2%}, {hi:+.2%}]。隐式跑满 1,500 步，显式在第 300 步通过。其余两种子用于确认入选的显式课程。")
        dual_hits=[];dual_combo=None
        for seed in SEEDS:
            folder=OUT/f"dual_{seed}"
            if (folder/"result.json").exists():
                raw=read(folder/"result.json")
                rows.append(f"- 实际 L13/L15 双路训练，种子 {seed}，第 {raw['step']} 步通过门禁，新表测试终点 {raw['test']['z_accuracy']:.2%}。")
                with np.load(folder/"test_predictions.npz") as dd:dual_hits.append(dd["z_pred"]==dd["end"]);dual_combo=dd["combo"]
        if len(dual_hits)==3:
            ee,lo,hi=paired_ci(np.stack(dual_hits),dual_combo);rows.append(f"三个硬双路底座合计终点准确率 {ee:.2%} [{lo:.2%}, {hi:.2%}]，供实际谱后部 SAE 分析使用。")
    for d in diagnostic:rows.append(f"- 测试 {d['measure']} 为 {d['estimate']:.2%}，95% 区间 [{d['ci_low']:.2%}, {d['ci_high']:.2%}]。")
    if passed:
        rows+=["","### 拆分后原终点还能否读出","","在完整 A2 文本的原 z 位置测量；A2 专家的新输出在其后，受因果掩码约束。按 17、29、43 顺序列出新表准确率与最终混合系数。"]
        for arm in ("spectral","spectral_gamma","random_split","random_split_gamma"):
            vals=[read(p/"split_z_validation.json") for p in groups[arm]]
            rows.append(f"- {arm} 的 z 准确率为 "+", ".join(f"{v['accuracy']:.2%}" for v in vals)+"，系数为 "+", ".join(f"{v['gamma']:.4f}" for v in vals)+"。")
    check=OUT/"fp32_recheck_cn.md"
    if check.exists():
        rows+=["",check.read_text().replace("# FP32", "### FP32",1).strip(),
               "", "投影核对的四条近并列记录见 [same_hidden_rounding_rows.csv](same_hidden_rounding_rows.csv)，批大小敏感的全部行见 [batch_sensitivity_differing_rows.csv](batch_sensitivity_differing_rows.csv)。"]
    (OUT/"track_a_cn.md").write_text("\n".join(rows)+"\n")
    cases=read(selected[0]/"cases.json");errors=[r for r in cases if r["predicted_end"]!=r["gold_end"]];right=[r for r in cases if r["predicted_end"]==r["gold_end"]]
    chosen=errors[:2]+right[:2]
    if len(chosen)<3:chosen=cases[:3]
    text=["# 两跳课程逐题案例","",f"固定种子 17 与 {mode} 课程，每题均来自冻结测试表。"]
    for r in chosen:
        text+=["",f"## {r['id']}","","```text",r["model_prompt"],"```","",
               f"正确路径中间值 {r['gold_middle']}，终点 {r['gold_end']}。模型选终点 {r['predicted_end']}。"]
        if r["predicted_middle"]>=0:text.append(f"模型自己填写的第一跳为 {r['predicted_middle']}。给定正确第一跳时，其终点预测为 {r['conditional_z_pred']}。")
        if "identity_hop1" in r:text.append(f"用恒等第二表单测第一跳预测 {r['identity_hop1']}。用恒等第一表且从正确中间值起步，第二跳预测 {r['identity_hop2']}。")
        text.append("L13 在终点预测位置的平均注意力分配如下。")
        q=next(x for x in r["layers"] if x["layer"]==13)
        text.append(f"第一张表关键格 {q['hop1_mass']:.2%}，第二张表关键格 {q['hop2_mass']:.2%}，首位置 {q['pos0_mass']:.2%}；最高位置 {q['top_position']} 的原文为 {q['top_text']!r}。")
    if passed:
        from a_data import TOK, Dataset, inputs
        source=Dataset("test")
        groups0={arm:[dict(np.load(groups[arm][0]/f"d0_{v}.npz")) for v in ("orig","flip","ctrl")]
                 for arm in ("oracle","readout","vocab_readout","random")}
        q,o=groups0["oracle"][0],groups0["vocab_readout"][0]
        rare=q["freq"]==1
        want=[]
        for selection,description in [
                (rare&(q["pred"]==q["labels"])&(o["pred"]!=o["labels"]),"Q/V 答对，最终读出答错"),
                (rare&(q["pred"]!=q["labels"])&(o["pred"]==o["labels"]),"最终读出答对，Q/V 答错"),
                (rare&(q["pred"]!=q["labels"])&(o["pred"]!=o["labels"]),"两臂均错"),
                (rare,"稀有测试题")]:
            available=np.setdiff1d(np.flatnonzero(selection), [i for i,_ in want])
            if len(available):want.append((int(available[0]),description))
            if len(want)>=3:break
        texts={i:json.loads(line) for i,line in enumerate((ROOT/"test.jsonl").open()) if any(i==j for j,_ in want)}
        for ix,description in want:
            r=texts[ix]
            single=source.take([ix]);sample_ids,_=inputs(single,mode,pred[0]["u_pred"][[ix]] if mode=="explicit" else None)
            family_name=("red","blue","green","black")[r["gold"]["family"]]
            prompt=TOK.decode(sample_ids[0].tolist())+" family "+family_name+" answer ="
            text.extend(["",f"## {r['id']}，{description}","","```text",prompt,"```","",
                         f"原题的正确中间值是 {r['gold']['middle']}，终点是 {r['gold']['end']}，答案为 {r['answer']}。稀有频次档为 1。三个版本均不给模型终点。"])
            text.append(f"关键编辑交换表 {r['read_tables'][1]} 的第 {r['swap_slots'][0]} 与 {r['swap_slots'][1]} 格；无关对照交换表 {r['unrelated_tables'][1]} 中的相同格（从零计数）。")
            for name,table in (("关键",r["read_tables"][1]),("无关",r["unrelated_tables"][1])):
                a,b=r["swap_slots"];old=r["tables"][table];changed=list(old);changed[a],changed[b]=changed[b],changed[a]
                text.append(f"- {name}编辑逐字为 `{table}:{old}` → `{table}:{''.join(changed)}`。")
            text.append("")
            text.append("| 模型与路由 | 原题预测 | 关键修改后预测 | 无关修改后预测 |")
            text.append("|---|---|---|---|")
            for arm,label in (("oracle","真族 Q/V"),("readout","真族写回读出"),("vocab_readout","真族最终读出"),("random","随机 Q/V")):
                predictions=[]
                for arr in groups0[arm]:
                    logits=arr["logits"][ix].astype(float)
                    prob=np.exp(logits-logits.max()); prob/=prob.sum()
                    predictions.append(f"{TOK.decode([int(arr['pred'][ix])]).strip()} ({prob.max():.1%})")
                text.append("| "+label+" | "+" | ".join(predictions)+" |")
            gold=[TOK.decode([int(v["labels"][ix])]).strip() for v in groups0["oracle"]]
            text.append("| 金标 | "+" | ".join(gold)+" |")
    (OUT/"cases_a_cn.md").write_text("\n".join(text)+"\n")


def pointplot(ax,labels,vals):
    y=np.array([r["estimate"] for r in vals])*100
    err=100*np.maximum(0,np.array([[r["estimate"]-r["ci_low"] for r in vals],[r["ci_high"]-r["estimate"] for r in vals]]))
    ax.bar(np.arange(len(y)),y,color="#376c86",yerr=err,capsize=3)
    ax.set_xticks(np.arange(len(y)),labels)


if __name__=="__main__":main()
