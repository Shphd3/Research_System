# Research terminology

Use these established meanings within their recorded scope. Keep an experiment-specific definition with the experiment. The researcher confirms changes to established meanings.

## Established terms

The following entries retain their approved meanings. Both names locate the same entry in existing records.

| Term | Name used in project records | Meaning and scope |
|---|---|---|
| common component (`common`) | 公共成分 | Something several objects share under a stated criterion. Identify the objects and scope, such as a node, task or sample set. Representational sharing alone establishes neither functional necessity nor equality to the mean, a high-frequency feature, or an ancestor's output. |
| specialized component (`specialized`) | 专门成分 | A component associated with a condition, branch or task and shared by a subset. Functional necessity needs separate evidence. Frequency and label granularity alone establish no expert benefit. |
| expert | 专家模块 | A module that carries part of the conditional computation. Its learned specialization and semantic role are empirical questions. |
| mixture of experts (`MoE`) | 混合专家模型 | A model in which a router selects or combines experts. The architecture determines its hierarchy and sparsity. |
| router (`Router`) | 路由器 | A mechanism that selects or scores experts for an input. Identify an offline predictor of a route as a probe. Expert utility needs its own measurement. |
| classification margin (`margin`) | 分类间隔 | A signed distance from a decision boundary or a difference in scores. Give the definition, normalization and reported quantile where applicable. |
| next-token prediction (`NTP`) | 下一词元预测 | Predicting the next token from the preceding tokens. The objective leaves the optimizer and the order in which features are learned open. |
| principal component analysis (`PCA`) | 主成分分析 | A linear decomposition into orthogonal directions ordered by sample variance. Semantic meaning, expert utility and causality need independent evidence. |
| out-of-distribution test (`OOD`) | 分布外测试 | Evaluation under a specified change from the training distribution. Identify the change. |
| linear probe (`probe`) | 线性探针 | A restricted linear readout fitted to frozen representations to measure accessible information about a specified target. Native use and causal utility require separate tests. |

## Terms that need context

- For a **residual**, name the object being decomposed, such as an activation, function or parameter update. For a **nuisance**, give the target relative to which it is irrelevant.
- For a **split**, give the object, criterion and purpose, such as a data partition or a routing rule.
- For a **Dense** baseline, state the model size and active computation. For a **Flat MoE**, identify what the router and experts see and how many experts are active. For a **Tree**, identify the nodes, branch rule and computation along a path.
