"""Mechanism tables and text-grounded checkpoint snapshots for the E03 report."""
import json
import pandas as pd


def diagnostics(path, arms, maybe, one, fmt):
    a=path/"analysis"
    c=maybe(a/"boundary_cache_geometry_ci.csv")
    w=maybe(a/"learned_operators_by_stage_ci.csv");cross=maybe(a/"cross_layer_qo_ci.csv")
    coordinates=maybe(a/"consumer_cache_coordinate_qo_ci.csv")
    rows=["","## 逐项与学长所述 YOCO 机制比较","",
          "学长给出的参照包含 75 步键缓存头一能量 99.1%、575 步约 17.6%、前八维子空间重合 0.681，以及 550–650 步间损失下降和梯度跃升。这些数字属于另一项训练。本实验的 L5 固定文档各有 171、183、172、178 个非首词元，矩阵宽 256，单文档的秩上限相应为 171、183、172、178。在这组文档上不能直接复刻学长报告的绝对有效秩 186.7。","",
          "| 组别 | 75 步能量有效秩 | 575 步能量有效秩 | 575 步按奇异值的有效秩 | 550→575 头一方向夹角 ° | 550→575 前八方向重合 | 初始→575 前八方向重合 |",
          "|---|---|---|---|---|---|---|"]
    for arm in ["G1","G2","G4","G4free","G5gate","G5cluster"]:
        if arm not in arms:continue
        def cc(step,metric,dec=2):
            return fmt(one(c,arm=arm,op="K",centered=False,step=step,metric=metric),1,dec)
        rows.append("| "+arm+" | "+" | ".join([cc(75,"erank_energy"),cc(575,"erank_energy"),cc(575,"erank_sv"),
                                               cc(575,"angle_previous"),cc(575,"overlap8_previous",3),cc(575,"overlap8_initial",3)])+" |")
    rows+=["","权重按算子单独汇总。Q 的右奇异方向表示读取时所用的残差输入方向，O 的左奇异方向表示写回残差的方向。下表给出按奇异值归一化的有效秩，范围为 1 到 256。","",
           "| 组别与算子 | 初始 L6–L9 | 最后 L0–L4 | 最后 L5 | 最后 L6–L9 |","|---|---|---|---|---|"]
    for arm in ["G1","G2","G4","G4free"]:
        if arm not in arms:continue
        for op in ["Q","O"]:
            cells=[fmt(one(w,arm=arm,step=s,stage=g,op=op,metric="erank_sv"),1,1) for s,g in
                   [(0,"L6-L9"),(1000,"L0-L4"),(1000,"L5"),(1000,"L6-L9")]]
            rows.append(f"| {arm} {op} | "+" | ".join(cells)+" |")
    rows+=["","下表分别测量 Consumer 层之间的方向重合。缓存坐标中的 Q 取输出侧左奇异方向，O 取输入侧右奇异方向，各比较六对 Consumer 层。随机独立前 16 方向的预期为 0.0625。学长报告为独立 KV_up 的右奇异空间，本实验直接使用 L5 的 256 维共享键值。","",
           "| 组别与算子 | 残差坐标 Step 75 | 残差坐标 Step 575 | 残差坐标 Step 1000 | 缓存坐标初始 | 缓存坐标最终 |",
           "|---|---|---|---|---|---|"]
    for arm in ["G1","G2","G4","G4free"]:
        if arm not in arms:continue
        for op in ["Q","O"]:
            cells=[fmt(one(cross,arm=arm,step=s,op=op,layer_pair_group="within L6-L9",metric="overlap16"),1,3) for s in [75,575,1000]]
            cells += [fmt(one(coordinates,arm=arm,when=s,op=op,metric="overlap16"),1,3) for s in ["initial","final"]]
            rows.append(f"| {arm} {op} | "+" | ".join(cells)+" |")
    phase=maybe(a/"phase_all_windows.csv")
    if not phase.empty:
        rows+=["","每个种子的 550–650 步窗口实际梯度和损失列在 [逐窗量](analysis/phase_all_windows.csv)。下表在各种子内部先取该历史区间的最大梯度比和最大降速提升，再汇总三种子的范围。两个峰可以出现在不同窗口。","",
               "| 组别 | 最大梯度比范围 | 最大降速提升范围，nat/25 步 | 联合候选次数 |","|---|---|---|---|"]
        for arm in ["G1","G2","G4","G4free","G5gate","G5cluster"]:
            if arm not in arms:continue
            v=phase[(phase.arm==arm)&(phase.historical_window)]
            peak=v.groupby("seed")[["grad_p90_vs_prevmedian","loss_drop_acceleration"]].max()
            grad=peak.grad_p90_vs_prevmedian;accel=peak.loss_drop_acceleration
            rows.append(f"| {arm} | {grad.min():.2f}–{grad.max():.2f} | {accel.min():.3f}–{accel.max():.3f} | {int(v.joint_candidate.sum())}/15 |")
    dcache=maybe(a/"boundary_cache_change_from_75_ci.csv")
    dw=maybe(a/"operator_change_from_initial_ci.csv")
    dx=maybe(a/"cross_layer_change_from_initial_ci.csv")
    if "G2" in arms and not dcache.empty and not dw.empty and not dx.empty:
        pick=lambda table,**criteria: one(table,arm="G2",**criteria)
        k=fmt(pick(c,op="K",centered=False,step=75,metric="top1"))
        kd=fmt(pick(dcache,op="K",centered=False,step=575,metric="top1"))
        rot=fmt(pick(c,op="K",centered=False,step=575,metric="overlap8_previous"),1,3)
        angle=fmt(pick(c,op="K",centered=False,step=575,metric="angle_previous"),1,1)
        qdiff=fmt(pick(dw,op="Q",step=1000,stage="L6-L9",metric="erank_sv"),1,2)
        odiff=fmt(pick(dw,op="O",step=1000,stage="L6-L9",metric="erank_sv"),1,2)
        shallowq=fmt(pick(dw,op="Q",step=1000,stage="L0-L4",metric="erank_sv"),1,2)
        xm=[fmt(pick(dx,op=op,step=1000,layer_pair_group="within L6-L9",metric="overlap16"),1,3) for op in ["Q","O"]]
        rows+=["","**以共享 KV 单路 G2 逐项判断。**","",
               f"- **早期 rank-1 与缓存展开。** 75 步的头一能量为 {k}%，明显低于历史 99.1%。同一文档从 75 到 575 步的头一能量变化为 {kd} pp，支持本任务键缓存随训练分散到更多方向。",
               f"- **相变时点与奇异向量切换。** 550 到 575 步的头一夹角为 {angle}°、前八维重合为 {rot}。在同一窗口比对损失加速、梯度和 K 谱，G2 三个种子完整扫描的联合命中合计为 {int(phase[phase.arm=='G2'].joint_candidate.sum())} 次。",
               f"- **Q/O 局部谱集中。** Consumer 最终相对初始的奇异值有效秩差，Q 为 {qdiff}、O 为 {odiff}。L0–L4 的 Q 变化为 {shallowq}。层范围与算子强度需要分别判断。",
               f"- **跨层是否趋于正交。** Consumer 的前十六维重合较初始化的配对变化在 Q 输入侧为 {xm[0]}，在 O 输出侧为 {xm[1]}。正方向表示各层在这些残差坐标中更趋一致。共享缓存坐标的两项独立终点测量见上表。",
               "- **高频先学、长尾后学。** 这一解释要求几何变化后同时看到稀有新题改善和关键事实交换双对提升。把上面的曲线与未见档案的测量并读，才能判断这里是否出现预期的长尾学习。"]
    arch=maybe(a/"paired_cache_architectures.csv");area=maybe(a/"paired_cache_early_area.csv")
    if {"G2","G4"}.issubset(arms) and not area.empty and not arch.empty:
        s=fmt(one(arch,arm="G4",baseline="G2",step=575,op="K",centered=False,metric="top1"),100,2)
        integ=fmt(one(area,arm="G4",baseline="G2",metric="average_k_top1_gap_to_575"),100,2)
        ranks=fmt(one(area,arm="G4",baseline="G2",metric="average_k_erank_energy_gap_to_575"),1,2)
        rows+=["",f"**正交专家有无加快缓存展开。** 与共享 KV 单路 G2 在同一文档和种子配对，G4 在 575 步的头一能量差为 {s} pp。事后用 0–575 步曲线积分除以 575 作辅助描述，G4 的平均头一能量差为 {integ} pp、平均能量有效秩差为 {ranks}。头一能量较高表示缓存相对更集中。[逐检查点配对差](analysis/paired_cache_architectures.csv) · [早期积分](analysis/paired_cache_early_area.csv)"]
    p=maybe(a/"patch128_attention_ci.csv");fam=maybe(a/"patch128_attention_within_family_ci.csv")
    if p.empty:return rows
    rows+=["","## 128 道题中各层把多少注意力给了真实前提","",
           "每题取答前末位置的原生 attention softmax，在四头之间平均。第一跳取人物关系事实里的正确中间实体词元，第二跳取正确属性值词元，错值为同一档案同规则族另外三个属性各自的平均。第一位置单列。下表均为百分比。","",
           "| 组别 | 层 | 分支 | 第一跳 | 第二跳 | 同族单个错值 | 第一位置 |","|---|---|---|---|---|---|---|"]
    for arm,branch in [("G2","root"),("G4","root"),("G4","leaf")]:
        if arm not in set(p.arm):continue
        for l in range(6,10):
            cells=[fmt(one(p,arm=arm,layer=l,branch=branch,metric=m),100,2) for m in ["hop1","hop2","distractor_mean","position0"]]
            rows.append(f"| {arm} | L{l} | {branch} | "+" | ".join(cells)+" |")
    if not fam.empty:
        names=["工作地→天气","队伍→路线","物品→防护属性","导师→权限"]
        rows+=["","下表按四种检索任务展开第二跳正确值减同族错值的注意力百分点，每个族 32 题，种子和四种问法配对重抽。正值表示正确值获得更多注意力。","",
               "| 组别 / 分支 | 规则族 | L6 | L7 | L8 | L9 |","|---|---|---|---|---|---|"]
        for arm,branch in [("G2","root"),("G4","root"),("G4","leaf")]:
            if arm not in set(fam.arm):continue
            for f,n in enumerate(names):
                cells=[fmt(one(fam,arm=arm,layer=l,branch=branch,family=f,metric="hop2_minus_other"),100,2) for l in range(6,10)]
                rows.append(f"| {arm} {branch} | F{f} {n} | "+" | ".join(cells)+" |")
    bf=maybe(a/"patch128_minus_random.csv")
    fp=maybe(a/"patch128_fp32trunk_minus_random.csv")
    if not fp.empty:
        total=maybe(a/"patch128_fp32trunk_effects_paired.csv")
        if {"G2","G4"}.issubset(set(fp.arm)):
            whole=[fmt(one(total,arm=arm,layer=6,branch="whole",treatment="paired_activation",metric="overall_key_flip"),1,6)
                   for arm in ["G2","G4"]]
            rows+=["",f"全主干 FP32 回放中，整题交换的原答案相对新答案分差改变为 G2 {whole[0]} nat、G4 {whole[1]} nat。两组区间均越过零，直接用 nat 报干预量保留了分母接近零的信息。"]
        rows+=["","将主干和完整词表投影全部改用 FP32 重放同样的检查点。表格列关键交换相对同距无关交换的定向补丁效果，并已减同范数随机对照，单位 nat。每行覆盖全部 128 题。","",
               "| 组别 / 分支 | L6 | L7 | L8 | L9 |","|---|---|---|---|---|"]
        for arm,branch in [("G2","whole"),("G4","whole"),("G4","root"),("G4","leaf")]:
            if arm not in set(fp.arm):continue
            cells=[fmt(one(fp,arm=arm,layer=l,branch=branch,metric="key_minus_ctrl"),1,5) for l in range(6,10)]
            rows.append(f"| {arm} {branch} | "+" | ".join(cells)+" |")
    joint=maybe(a/"patch128_simultaneous16.csv");joint32=maybe(a/"patch128_fp32trunk_simultaneous16.csv")
    if not joint.empty and not joint32.empty:
        pos=int(((joint.lo>0)|(joint.hi<0)).sum())
        pos32=int(((joint32.lo>0)|(joint32.hi<0)).sum())
        one32=fp[fp.metric=="key_minus_ctrl"]
        nraw=int(((one32.lo>0)|(one32.hi<0)).sum())
        rows+=["",f"16 个单层/单分支检验共享同一题组。每次同时重抽种子和规则族，取这 16 个标准化中心偏差的最大绝对值，形成整体 95% 同时区间。BF16 主干有 {pos}/16 个区间排除零。全 FP32 的逐项区间有 {nraw}/16 个排除零，整体同时区间为 {pos32}/16。[BF16 同时区间](analysis/patch128_simultaneous16.csv) · [FP32 同时区间](analysis/patch128_fp32trunk_simultaneous16.csv)"]
        receipts={}
        for variant in ["readout_patch_128","readout_patch_128_fp32trunk","readout_patch_128_exactsign"]:
            receipts[variant]=[json.loads(file.read_text()) for file in path.glob("G*/"+variant+"/receipt.json")]
        rnd=receipts["readout_patch_128"]
        single=receipts["readout_patch_128_fp32trunk"]
        if len(rnd)==len(single)==6:
            bf_error=[100*r["relative_norm_rounding_error_p95"] for r in rnd]
            fp_error=max(100*r["relative_norm_rounding_error_p95"] for r in single)
            rows+=["",f"在 BF16 将随机方向加回原写入时，实际范数相对目标的误差第 95 百分位落在 {min(bf_error):.1f}%–{max(bf_error):.1f}%（按模型和种子分列）。相同高斯对照在全 FP32 的最差第 95 百分位为 {fp_error:.3f}%。判断微小干预效应以全 FP32 实际范数为参照。"]
        signs=receipts["readout_patch_128_exactsign"]
        signed=maybe(a/"patch128_exactsign_simultaneous16.csv")
        if len(signs)==6 and not signed.empty:
            nonzero=int(((signed.lo>0)|(signed.hi<0)).sum())
            frac=[100*s["changed_sign_fraction_median"] for s in signs]
            rows+=["",f"额外在 BF16 作随机正交符号翻转，逐坐标核验加回后与实测扰动的绝对值完全相等。每个运行在非零坐标中被随机翻转符号的中位比例为 {min(frac):.1f}%–{max(frac):.1f}%。严格保能量后仍有 {nonzero}/16 个同时区间排除零。[逐坐标保能量补丁](analysis/patch128_exactsign_simultaneous16.csv)"]
    if (path/"G4_17/readout_patch_128/receipt.json").exists():
        from data_panel import load_text, LINKS
        from data_generate import RE_SECOND
        docs=load_text("test")
        v=pd.read_csv(path/"G4_17/readout_patch_128/single_write_effects.csv.gz")
        v=v.query('frequency==1 and layer==9 and branch=="whole" and treatment=="paired_activation" and test=="key" and direction=="noising"')
        rows+=["","### 四个可核查的稀有问法","",
               "从固定补丁面板的每个族取行号最小的稀有题。使用种子 17 的 G4，给原题答前的 L9 整个 attention 写入换成关键编辑题的 L9 写入。概率均指原答案在四候选中的条件概率。"]
        for f in range(4):
            x=v[v.family==f].sort_values("row_id").iloc[0];doc=docs[int(x.row_id)]
            before=doc["versions"]["orig"];after=doc["versions"]["key_edit"];u=doc["u"]
            def second(text):
                for sent in text.splitlines():
                    match=RE_SECOND[f].fullmatch(sent)
                    if match and u in [match["x"],match["y"]]:return sent
                raise ValueError(doc["id"])
            edge=LINKS[f].format(p=doc["person"],x=u)
            rows+=["",f"- **F{f} · {doc['id']}**　问句 “{doc['question']}” 第一跳为 “{edge}” 第二跳由 “{second(before['text'])}” 改为 “{second(after['text'])}”。正确答案由 **{before['answer']}** 改为 **{after['answer']}**。原题给 {before['answer']} {100*x.p_old_four_before:.3f}%，单换 L9 后为 {100*x.p_old_four_after:.3f}%。"]
    rows+=["","逐题原始输出保留了两个方向、每个模块的等范数随机方向、原金标全词表概率以及每题的词元坐标。正负方向取均值，再比较关键和精确同距对照，并与同能量随机方向配对计算差值。[正式干预与随机方向之差](analysis/patch128_minus_random.csv) · [每个族及问法的区间](analysis/patch128_patch_within_family_ci.csv)"]
    return rows
