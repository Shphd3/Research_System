# 逐轮版本替换与保留策略

[问题](../../../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [事先预测、事后追加及结果](../../../../research/small-model-moe/main/explore/1216_loop_refresh/log.md) · [报告及数字](../../../../daily_research_reports/1216/loop_literature/) · [执行目录](/data/250010109/MoE_Router/experiments/1216_loop_refresh/)

## 复算

运行目录已保留原件。如需重跑，先将脚本复制到同级新目录并改到新的执行路径，避免覆盖原始模型读数。表格文件由汇总代码写到同级复制仓相同日期的报告目录，在需要保留原表时将脚本的报告目录也指向新的位置。仅需复算图时，直接用现成表运行 build.py。

```bash
cd Projects/small-model-moe/code/1216_loop_refresh
source ../1215_rank_function/env.sh
# 在新副本将 measure.py 的 OUT 改成新目录，建立该目录。
out=$(python -c 'from measure import OUT; print(OUT)')
python measure.py smoke
python measure.py full
python verify.py
g++ -std=c++17 -O2 -fPIC -shared online.cpp -o "$out/online.so"
python online.py
python summarize.py
python frequency.py
python replay.py
python stratify.py
python pool.py
python mass.py
python score_mass.py
python bias.py
python score_bias.py
python build.py
```

脚本依赖相邻的 1215_rank_function 和 1205_looped_layer_exp1 实现。执行前在仓库根按[记录的四个 ID](../../../../research/small-model-moe/main/explore/1216_loop_refresh/log.md)运行资产检查。重放脚本校验 checkpoint，使用原文档因果掩码，保持全部可见词位。无模型更新。

## 表格与分母

- results.csv 的 main 是 A/B 双表掩码。check 和 online 使用显式 FP32 注意力，仍沿用原模型的层投影精度。三位数依次是 Q、K、V 来自第几轮。444 是本次参照。v16 表示固定 K4，只在含当前词的最近 16 处用 V4，其余 V3。kv16 表示在同样位置取新 K 和新 V。top3 / top4 是按对应轮当前查询前 16 更新 V。top3_oldk 全部用 K3。top3_kv 在选中处同时用 K4、V4。rand 为 4 次按查询随机抽位置的平均。selfrand 其中一处固定当前词。earliest 是文档最早 16 处。popular 是先前查询累计最高。lag 是上一位置 Q3 打分。均只在同文档可见位置选择。
- online.cpp 依据当前查询的第三轮分数，保留已持有的新版本。fifo 表示最近，instant 表示半数最近、另一半按当前关注，cum 为半数最近、另一半按累计关注。后缀表示总容量。v_ 前缀只约束 V，K4 完整。其余同时约束 K4、V4。无重取，用选择掩码模拟版本保留。各策略均有完整的 K3、V3 后备。第四轮仍计算稠密注意力。全量参考不使用任何退回。
- 检验数值用每个条件的真实 NLL 减去 444。两个条件相减的行用前者减后者，QxV 为 343−344−443+444。long128 在可见词位至少 128 的位置求均值。mass4 是入选位置在原生第四轮概率中的总量。same_set_fraction 和 top3_recall 都以第三轮前 16 的实际长度为分母。coverage.json 给出 A/B 各组教师特征的支持数、选择并集与版本存活峰值。
- results.csv 中 high、mid、low 是教师特征。先在每个特征激活位置上算均值，再跨特征等权。要求面板激活至少 8 次且跨至少 4 条序列。same_id_gap 是固定目标 ID 校正后的低减高。frequency.json 将两策略的差按目标词元 ID 分解。单次出现词的组内残差为零。该校正改变问题，不能推断自然语义频率。
- token.csv 和 pooled.csv 中的 high、mid、low 均为训练文件词表频率。按出现过的非分隔符词元类型近等分三桶，再按评估位置计均值。seen 指当前打包序列同一文档内可见前缀出现过相同的目标 ID。new 指未出现，不保证完整文档更早部分没出现。n 为位置数，差中 n2 或 second_n 给第二个子组的位置数。cum-instant 为累计减当前，正值表示当前更好。pooled 仅合并 C/D，未将 A/B 混入。
- 全量点为每个受测位置等权。配对差逐位先减。组内比率用各序列内中心化后除总支持数的影响量，配对相减。按序列聚类估计标准误，乘以双侧 95% t 分位数。合并时按 128 条序列重算。短语个案取自分析后挑出的可读示例，见执行盘 cd_examples.json 第 1 号条目（从 0 开始）。
- 代码的固定执行路径、依赖快照和输入哈希可在执行目录核对。旧任务记录未重写。图数据来自 pooled.csv、decomposition.csv 和 bias.csv，作者文献判断在 literature.md。没有缓存系统性能实测。

## 低频得分的追加核查

- decomposition.csv 基于复核批 C、D。i 表示即时，c 表示累计。两个字母依次决定 K、V 的新版保留位置。nll 为真实答案损失。mass_low 是低频集合负对数概率。within_low 是集合中条件化的答案损失。new 在低频集合上再剔除前文出现过的词元。total 为 cc−ii。K 为 ((ci−ii)+(cc−ic))/2，V 为 ((ic−ii)+(cc−ci))/2，交互为 cc−ic−ci+ii。两项平均贡献之和已为总效应，交互不再次相加。
- bias.csv 的 I、C 和 B 分别为即时、累计和在即时输出上加统一偏移。b 只在 A/B 由两种策略的概率拟合。mass 是预测给低频组的概率，binary 是下一词是否低频的二分类损失，nll 是完整词表的真值损失。其余目标包括高频和中频。ratio 是两种做法相对即时策略的低频损失下降量之比。区间在拟合结果固定后计算。
- 例句 C 的序列索引 61、列 3349 可在 replay5.npz 的 idx、pos 定位。mass5.npz 同一索引的 ii_low、cc_low 取负指数是低频组概率，ii、cc 取负指数是正确词概率。两者相除为条件概率。
