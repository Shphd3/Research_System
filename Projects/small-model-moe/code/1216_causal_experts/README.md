# 从下一词预测中学习公共判断与条件改写

[问题 12.13](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_13_causal_experts_anchor.md) · [各轮事前判据、反例与结果](../../../../research/small-model-moe/main/explore/1216_causal_experts/log.md) · [本机执行归档](/data/250010109/MoE_Router/experiments/1216_causal_experts) 

这里的模型从零训练。公共模型、门和各路预测都从后继词学习。训练输入是普通词元序列。没有预先为商品投票，没有按规则分簇，也不把词频、题型、仓号、答案位置或规律分组作为模型特征。合成语料的词表由生成器提供，真实语料用训练来源文档的 byte BPE。前缀相等、可见范围、函数形式和分支数是设计者给定的。所有分支都会计算，本仓的 Top-2 也用稠密张量模拟。

## 哪些代码决定预测

| 入口 | 操作 | 需要比较 |
|---|---|---|
| [model.py](model.py) 与 [expert.py](expert.py) | 归一化 Transformer 隐状态打词表分，另用查询在已读位置分配质量。把指向同一个词元的概率相加。门和地址只能使用当前及之前的词元。 | dense、one、grid1、gridpast1、gridpast |
| [risk.py](risk.py) | risk_all_10 在每个位置加 0.10 ℓ²/8，ℓ 为最终预测的 NLL。相当于该位置的梯度乘 1+0.025ℓ。不会告诉模型哪些词属于长尾。 | 同样损失给普通 LM 和强指针对照 |
| [restricted.py](restricted.py) 与 [prediction.py](prediction.py) | 重训常数门、仅长度门和本地主干上的 CPLM 式读出。 | 区分额外通路、如何选路、如何寻址 |
| [standard.py](standard.py) 与 [internal.py](internal.py) | 额外末端 FFN 或偶数层 Top-2。intra_total 与 intra_active 分别匹配 FFN 总宽和所选宽，bal 只对之后批次施加计数偏置。 | 不能将总参数、有效宽度和本实现算量当作同一个约束 |
| [separate.py](separate.py) 与 [switch.py](switch.py) | 公共词表和条件改写分别得到梯度。公共模型每层最多向前看四词。改写门对整个前缀的词证据池化，降低公共路径容易读到的位置的权重。 | 实际注意力传播、同窗口均匀权、单路改写与多路 |
| [hybrid.py](hybrid.py) | 同一模型加入位置回读和改写。p60 每层起点 floor(.6t)，t 从零起。改写强度可固定、读公共分布或从 h 学习。 | 保留原门和位置预测，单关编辑。与完全相同窗口的重训版本核对 |
| [study.py](study.py) | 为每个文档单独记录已读词向量或其相对公共预测的残差，按问题环境给向量的各段不同读出权重，给词表加低秩修正。 | 等词表预算的 static、count、center、post、signal、surprise、select |
| [transfer.py](transfer.py) | 由配方字符串构造精确模型。其他旧实现用于反例和消融。 | 别把不同轮、不同种子当配对结果 |

位置读出对可见位置 j 用 [hⱼ,hⱼ₋₁] 作键，最早的前态补零。查询来自 hₜ。匹配特征是已读前缀内两个位置上的 token id 是否相同。每路在 9×9 偏移范围内从零学习权重。若刚读到的 xₜ 在上一时刻得到某个来源的高支持，下一位置可以调高这一来源的后一个词的分数。门还可以使用地址集中度。禁用任何一路只用于干预。对同一个目标词 y，纯混合模型中分支 e 的训练责任为 πₑPₑ(y) / ΣₖπₖPₖ(y)。先预测才有目标标签。已读词的反馈可以并行计算，禁止用下一词的责任决定当前门。

D18 的改写是对公共分布进行低秩映射。公共输出 z，概率 p，保留权 π₀，改量为 0.5 π₀ z + 16 Σₑ πₑ (p L) Bₑ。L 共享，每个 Bₑ 独立。公共损失按原 z 计算，改写损失对 z 停止反传，两组参数分别裁剪。p60 再用 β 乘全部改量，改后的词表分布与位置分支混合。干预时移植 π 保持 β 不变。实际注意力传播是位置可达性的近似，不能等同于因果重要性。

## 从文件还原运行

运行归档是不可覆盖的。原始训练的精确参数、日志、执行环境和代码以当轮存档为准。大文件保存在上方路径。使用已安装的本机 PyTorch，TensorBoard，NumPy 和项目运行层。分词另需 tokenizers。命令在本目录执行，除注明的仓库根命令外。

```bash
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CE_HOME=/data/250010109/MoE_Router/experiments/1216_causal_experts
python -m pytest -q test*.py
cat "$CE_HOME/sconfirm/src/argv.txt"
cat "$CE_HOME/d18_w61/src/argv.txt"
cat "$CE_HOME/remote/r8/release/r8.json"
(cd "$CE_HOME/remote/r8/release" && sha256sum --check --status code.sha256)
```

- [local.sh](local.sh) 每次复制仅本次运行的实现并检查输入，写入一个新目录。[train.py](train.py) 按有效预测目标而非含 padding 长度计学习率，保存初始主干哈希与样本流哈希。每个新配方先跑 `--smoke` 并在第 3 步保存，核对恢复到第 6 步与不间断更新的结果。正式跑之前读同一配置的检查结果。逐臂 `metrics.json` 和 `curve.jsonl` 含损失、样本量、时间和 GPU。
- [worlds.sh](worlds.sh) 对多个世界分别运行。S3、S4、S5 的语料分别见 [data_story.py](data_story.py)、[vary_layout.py](vary_layout.py)、[data_badge.py](data_badge.py)。后两种查询任务都用 [measure.py](measure.py) 的配对键。S5 的 usual、forward、reverse 表示默认、徽章、旗帜。D18、D19b 对应 [data_partial.py](data_partial.py)。条件换门由 [intervene.py](intervene.py)、[hybrid_audit.py](hybrid_audit.py) 实施，逐题结果由 [partial_results.py](partial_results.py) 核对。[badge_audit.py](badge_audit.py) 单独移植写入和读出。
- 真实语料见 [data_text.py](data_text.py)、[word_features.py](word_features.py)、[data_cloze.py](data_cloze.py) 和 [fresh.py](fresh.py)。分桶按训练目标的累计质量，末尾 20% 是目标事件覆盖量。完整英文词只计可确认首尾边界、有前导空格的 ASCII 字母词，大小写区分。完整词的首次出现以此前已计入的词为准。LAMBADA 以原版 OpenAI 形式的末词为准，每题末词的全部 BPE 都须在正确前缀下取第一名。目标长度已知，未检验生成何时停止。
- [recipes](recipes/) 里记录了远端各卡顺序。[launch.sh](launch.sh) 从仓库根准备 dry 版本、校验全部哈希和有效资产，再按当次资源授权提交。每张卡是独立模型，各卡先通过相同的恢复测试，全部成功才运行正式训练。每轮 `remote/<stage>/execution_certificate.json` 保留平台回执、设备、目标数、检查点摘要、启动和终态。复核任一历史结果无需再次提交。
- [confirm.py](confirm.py) 对所有配置先在 DEV 前半选定偏置后才做末评。原始门、固定偏置 −1、DEV 选择和单独词表分支各自留档。[real_results.py](real_results.py) 从逐位置预测重建分组和词级结果，以相同的 2,000 次种子与文档成对重抽给出差异区间。[routing_audit.py](routing_audit.py) 冻结其他量错配总门；[head_roles.py](head_roles.py) 先在开发集确定不同回读头，再在相同低频目标、距离和时间分箱匹配后测强制读出和交换。机制干预不替代最终预测。
- [stream.py](stream.py) 和 [next_token.py](next_token.py) 是增量推理实现。[pack_model.py](pack_model.py) 仅导出词表、权重、运行代码和校验值。该实现可在 CPU 使用，不做高性能推理声明。

## 文献在本项目中的作用

[Pointer Sentinel](https://arxiv.org/abs/1609.07843) 和 [CPLM](https://arxiv.org/html/2610.19247v1) 已经提供词表和位置竞争的先例。这里的 CPLM 比较复用自己的短主干和数据，未复现论文的大规模训练。[DeepSeekMoE](https://arxiv.org/abs/2401.06066) 区分共享与路由专家，[辅助损失以外的均衡方法](https://arxiv.org/abs/2408.15664) 启发层内对照。[The Myth of Expert Specialization](https://arxiv.org/abs/2604.09780) 和 [Specialization Before Routing](https://arxiv.org/abs/2612.03136) 提醒分清激活关联、功能和推理时可用的选择。本项目用重训受限门和冻结干预分别检验。我们没有作方法首创性裁定。训练目标与选词分解的文献比较见日志。

## 协作与复核

Astra 负责问题、候选、协议、训练、统计和独立复核。Neon High 在同一 Google 对话交付下列实现与测试。每次通过验收后按范围落地，随后整合到各轮代码。原始交接哈希与后续改动分别检查。Codex `01a27e01-aa37-7fb2-9715-8db9f5cfade0`，Google `9713e191-f163-47e7-a02b-9b89bae95b39`。

1. [AN-853BB7367C](/data/250010109/Research_System/.research/runtime/astra-neon/AN-853BB7367C/handoff.md)　因果 Transformer、词表与地址预测
2. [AN-EB98464A8B](/data/250010109/Research_System/.research/runtime/astra-neon/AN-EB98464A8B/handoff.md)　英文小故事和成对留出
3. [AN-F6D3234A46](/data/250010109/Research_System/.research/runtime/astra-neon/AN-F6D3234A46/handoff.md)　仓库与改写任务
4. [AN-DBC0CD5CCE](/data/250010109/Research_System/.research/runtime/astra-neon/AN-DBC0CD5CCE/handoff.md)　轻量词表修正
5. [AN-9B70932213](/data/250010109/Research_System/.research/runtime/astra-neon/AN-9B70932213/handoff.md)　部分可见的规则世界
6. [AN-D17E958F9C](/data/250010109/Research_System/.research/runtime/astra-neon/AN-D17E958F9C/handoff.md)　共享变换基
7. [AN-B90D66656C](/data/250010109/Research_System/.research/runtime/astra-neon/AN-B90D66656C/handoff.md)　输入输出嵌入控制
8. [AN-0B0D448C1D](/data/250010109/Research_System/.research/runtime/astra-neon/AN-0B0D448C1D/handoff.md)　层内 Top-2 对照
9. [AN-A18C9566F1](/data/250010109/Research_System/.research/runtime/astra-neon/AN-A18C9566F1/handoff.md)　增量推理与 KV 缓存
10. [AN-F4AE11A3C2](/data/250010109/Research_System/.research/runtime/astra-neon/AN-F4AE11A3C2/handoff.md)　四头和混合模型的逐步预测
11. [AN-EA038D9FA0](/data/250010109/Research_System/.research/runtime/astra-neon/AN-EA038D9FA0/handoff.md)　文档内低秩误差累积
12. [AN-2FCF4C67BA](/data/250010109/Research_System/.research/runtime/astra-neon/AN-2FCF4C67BA/handoff.md)　徽章和旗帜的交换任务

13. [AN-354E384343](/data/250010109/Research_System/.research/runtime/astra-neon/AN-354E384343/handoff.md)　同一异常记录的不同读出
14. [AN-53F66903D9](/data/250010109/Research_System/.research/runtime/astra-neon/AN-53F66903D9/handoff.md)　按语言损失学习写入门
15. [AN-70BDE775BB](/data/250010109/Research_System/.research/runtime/astra-neon/AN-70BDE775BB/handoff.md)　把是否读出和读出哪种答案分开
16. [AN-5E6F571908](/data/250010109/Research_System/.research/runtime/astra-neon/AN-5E6F571908/handoff.md)　分组文档记忆的逐词缓存
17. [AN-D4BC2500D9](/data/250010109/Research_System/.research/runtime/astra-neon/AN-D4BC2500D9/handoff.md)　共享低维词表坐标中的条件变换
18. [AN-7139FA1700](/data/250010109/Research_System/.research/runtime/astra-neon/AN-7139FA1700/handoff.md)　专家各自的因果写入
19. [AN-BE61D1DA70](/data/250010109/Research_System/.research/runtime/astra-neon/AN-BE61D1DA70/handoff.md)　同预算的标准、共享、级联路由和高维特征
20. [AN-D482CC6094](/data/250010109/Research_System/.research/runtime/astra-neon/AN-D482CC6094/handoff.md)　冻结状态的 TopK SAE 和删除方向
21. [AN-45CD781D3C](/data/250010109/Research_System/.research/runtime/astra-neon/AN-45CD781D3C/handoff.md)　只执行选中行的 Top‑2 及梯度核对
22. [AN-3966D45D6C](/data/250010109/Research_System/.research/runtime/astra-neon/AN-3966D45D6C/handoff.md)　按特征组分别选专家
23. [AN-D88705DA95](/data/250010109/Research_System/.research/runtime/astra-neon/AN-D88705DA95/handoff.md)　高维预测特征与条件读出
24. [AN-9130A2E808](/data/250010109/Research_System/.research/runtime/astra-neon/AN-9130A2E808/handoff.md)　单词表投影的低成本变体
25. [AN-A5231AE428](/data/250010109/Research_System/.research/runtime/astra-neon/AN-A5231AE428/handoff.md)　用预测前上下文给记忆寻址
26. [AN-373F4EE9FB](/data/250010109/Research_System/.research/runtime/astra-neon/AN-373F4EE9FB/handoff.md)　共享记忆四路及标准 FFN 的增量推理
27. [AN-A09857F1DC](/data/250010109/Research_System/.research/runtime/astra-neon/AN-A09857F1DC/handoff.md)　抽样反事实指导路由器和纠错矩阵
28. [AN-1A5A63DF00](/data/250010109/Research_System/.research/runtime/astra-neon/AN-1A5A63DF00/handoff.md)　拆开问题写入与读取的十种干预
29. [AN-6B8507D9F2](/data/250010109/Research_System/.research/runtime/astra-neon/AN-6B8507D9F2/handoff.md)　带持续时间的预测特征字典。父类接口同步接入，自动回执未完成。见[独立复核](/data/250010109/MoE_Router/experiments/1216_causal_experts/n29_audit/manual.json)。
30. [AN-BB61662E8A](/data/250010109/Research_System/.research/runtime/astra-neon/AN-BB61662E8A/handoff.md)　等预算的全局选择、汇总一次选择以及粗细两级选择
31. [AN-CA194798F1](/data/250010109/Research_System/.research/runtime/astra-neon/AN-CA194798F1/handoff.md)　分组路由在逐词缓存模式下只计算选中的 FFN，保留每层决定，和全序列结果核对。
32. [AN-78287AEB23](/data/250010109/Research_System/.research/runtime/astra-neon/AN-78287AEB23/handoff.md)　首专家先算出高维特征，再选其余专家。手算检查及训练计算量另见 [decision_validation.py](decision_validation.py)。
33. [AN-01172FFA7B](/data/250010109/Research_System/.research/runtime/astra-neon/AN-01172FFA7B/handoff.md)　用前一词的状态预测下一词路由，按预期与剩余分数分开选择，核对延迟。
34. [AN-4F362BFBF8](/data/250010109/Research_System/.research/runtime/astra-neon/AN-4F362BFBF8/handoff.md)　高维读出逐词缓存与增益状态。真实语料检查见 [check_feature_cache.py](check_feature_cache.py)，分解见 [feature_margin.py](feature_margin.py)。
35. [AN-815E06BFCD](/data/250010109/Research_System/.research/runtime/astra-neon/AN-815E06BFCD/handoff.md)　共享高维字典、可变专家系数及同均值对照。
36. [AN-A5CF4D1570](/data/250010109/Research_System/.research/runtime/astra-neon/AN-A5CF4D1570/handoff.md)　把额外历史偏差交给不同的读出变换，独立关闭写路由和读路由。
37. [AN-C579AA335F](/data/250010109/Research_System/.research/runtime/astra-neon/AN-C579AA335F/handoff.md)　把四个条件变换等价拆成公共矩阵、一次拆分与两个下级拆分。
38. [AN-7D49132DC0](/data/250010109/Research_System/.research/runtime/astra-neon/AN-7D49132DC0/handoff.md)　在同一次路由转移中，按预期分数变化选择可恢复的稀疏字典系数。
39. [AN-70C40202FA](/data/250010109/Research_System/.research/runtime/astra-neon/AN-70C40202FA/handoff.md)　四路条件选择高维记忆方向，固定筛选、均匀路由和稠密激活对照。[36 项和 CUDA 独立核验](/data/250010109/MoE_Router/experiments/1216_causal_experts/n39ind.log)。
40. [AN-1E5A98DDD2](/data/250010109/Research_System/.research/runtime/astra-neon/AN-1E5A98DDD2/handoff.md)　16 个问词、多种功能与嵌套例外。按原句独立[核对整套训练与评估数据](/data/250010109/MoE_Router/experiments/1216_causal_experts/n40ind.log)。
41. [AN-4349CEA4A3](/data/250010109/Research_System/.research/runtime/astra-neon/AN-4349CEA4A3/handoff.md)　公共变换、带符号的条件偏移和温度对照。
42. [AN-CD0D73A5B0](/data/250010109/Research_System/.research/runtime/astra-neon/AN-CD0D73A5B0/handoff.md)　用两批文档的方向一致性训练路由。
43. [AN-E6CCC73449](/data/250010109/Research_System/.research/runtime/astra-neon/AN-E6CCC73449/handoff.md)　保留公共梯度，独立调整专家差异谱。
44. [AN-C57E73B7E3](/data/250010109/Research_System/.research/runtime/astra-neon/AN-C57E73B7E3/handoff.md)　[父判断与两个子路由](local_tree.py) 及 [读出接入](tree_readout.py)。保留原四变换、写入与初始状态。比较固定、门控和省略二次修正。
45. [AN-4FD1ADBC14](/data/250010109/Research_System/.research/runtime/astra-neon/AN-4FD1ADBC14/handoff.md)　[前缀协方差](online_regression.py) 与 [条件读出](regression_memory.py)。有限步矩阵多项式、符号和对角对照，计算中只读历史。
46. [AN-3E0EF875A8](/data/250010109/Research_System/.research/runtime/astra-neon/AN-3E0EF875A8/handoff.md)　delta_bank.py 与 test_delta_bank.py。新加入的全变换和按方向变换，零输出初始化、前缀创新查询。与 residual_branch.py、parent_release.py 对接。
47. [AN-14EB038D6A](/data/250010109/Research_System/.research/runtime/astra-neon/AN-14EB038D6A/handoff.md)　pursuit.py 与 test_pursuit.py。组内先取一个方向，再按扣除第一批投影后的输入选第二个，接口见 pursuit_layers.py。
48. [AN-77DA7331FD](/data/250010109/Research_System/.research/runtime/astra-neon/AN-77DA7331FD/handoff.md)　按问题重选历史误差。每路比较不同历史选择与变换，保留固定、共用和均匀读对照。
49. [AN-826A97984C](/data/250010109/Research_System/.research/runtime/astra-neon/AN-826A97984C/handoff.md)　分离第二轮要更新的预测变换、路由、强度、写入和主干。按对象处理词表的共享权重。
50. [AN-C87E3D2862](/data/250010109/Research_System/.research/runtime/astra-neon/AN-C87E3D2862/handoff.md)　在可正可负的四路读出上增加只受下词损失监督的系数表，保留稀疏、稠密、固定及线性对照。
51. [AN-E3E38EB4CD](/data/250010109/Research_System/.research/runtime/astra-neon/AN-E3E38EB4CD/handoff.md)　离线重演 S42.4，使用浏览器实际计算 547895 个参数的下词分布，复核四路系数替换。
52. [AN-F26DEB4B71](/data/250010109/Research_System/.research/runtime/astra-neon/AN-F26DEB4B71/handoff.md)　八槽文档记忆递推、两种 FFN 组合和缓存测试。
53. [AN-3866D2FF81](/data/250010109/Research_System/.research/runtime/astra-neon/AN-3866D2FF81/handoff.md)　低维预览打分、两种稀疏权重与梯度校验。
54. [AN-290BA97A4A](/data/250010109/Research_System/.research/runtime/astra-neon/AN-290BA97A4A/handoff.md)　可微首现总量门与前缀、完整概率和梯度对照。
55. [AN-B0E2ED8129](/data/250010109/Research_System/.research/runtime/astra-neon/AN-B0E2ED8129/handoff.md)　单个路由读取事件摘要与分组误差，配套因果与梯度测试。
56. [AN-A842B7FB0A](/data/250010109/Research_System/.research/runtime/astra-neon/AN-A842B7FB0A/handoff.md)　分别复算稀有例外双对率、覆盖和精确配对世界区间。Astra 的 rare_evidence.py 另核原始数据、初始化和输入流。
57. [AN-77F3BB2518](/data/250010109/Research_System/.research/runtime/astra-neon/AN-77F3BB2518/handoff.md)　把公共记忆中同词项的读写增益从其余关联中分开。接入与重算见 test_discount_integration.py。
58. [AN-2758E74CDE](/data/250010109/Research_System/.research/runtime/astra-neon/AN-2758E74CDE/handoff.md)　用先前激活的预测特征记录词表误差，按下一位置激活读取。
59. [AN-C9BA8C8933](/data/250010109/Research_System/.research/runtime/astra-neon/AN-C9BA8C8933/handoff.md)　冻结文档的同位点打分修复和线性分解对照。
