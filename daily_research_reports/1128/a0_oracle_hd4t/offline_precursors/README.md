# 训练前研究过的其他分组

这里保留两条对理解方法有帮助的离线探索。正式三模型比较用的 16 叶教师及全部分组在上一级 clustering 中。

- **平坦七簇。** 用同 token 上超出独立期望的共现筛边，再做谱聚类；extend_tail.py 用文档中的投票和覆盖率把较少见的特征补回各簇。spectral_clusters.json、qwen_labels.npz 和 fresh_tail_clean.csv 提供原始分组与留出测量。这条线回答用常见线索能找回多少隐藏低频特征。
- **四父八叶。** tree16000/tree.py 在 16,000 篇前缀上重新拟合，branches.csv 和 feature_membership.csv.gz 可读出分支与成员，另存有覆盖核验及叶执行回放。这套方法与正式新 Oracle 共享采集的 Top-50 ID，但分树和特征名单不同。讨论预训练收益时请使用正式 16 叶树。
