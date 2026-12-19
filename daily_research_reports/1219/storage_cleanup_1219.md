# MoE 与 Loop 的存储释放和恢复记录

北京时间 2026-12-19 18:40。个人 AFS 配额为 2.2 TB，清理前已用 [1.7 TB](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/quota-before.txt)，复查已用 [1.2 TB](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/quota-after.txt)，按显示值估算尚余 1.0 TB。平台显示到 0.1 TB。

共迁移 32,221 个文件，另直接删除 696 个可再生 smoke 输出。按本地分配块扣除软链接及归档标记后，[目标路径净减](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/allocation.json) **536.254 GB**。审计目录另占约 0.298 GB。文件夹元数据及其他任务同期写入未计入净减。没有把 AOSS 占用算作本地占用。

## 用过的检查点

- [MoE 训练与干预](../../research/small-model-moe/main/explore/1217_unet_moe/real_end_to_end.md) 已对 E37–E49 进行训练核验，并用 E50–E52 研究 FFN 专家分发。已迁移清单包括 E48 八组的混训与终点各一份，E50–E52 十六组共 32 份。并非每个实验编号都会生成新权重。
- [较大模型与路由验证](../../research/small-model-moe/main/explore/1217_unet_moe/router_matching.md) 记录了 E62y 与 E62z 的复验。E62d、f、h 三份训练终点已转存。近期 E67–E70、E32sb、E70 引用的 N8e 原生配置和对应基线，以及 A13b 第 1,000 步恢复档、A13p 里程碑与续训点留在本地。
- [Loop 训练与冻结分析](../../research/small-model-moe/main/explore/1219_loop/log.md) 有 17 次训练、89 个检查点。迁走 55 个中间点。[浅层回读](../../research/small-model-moe/main/explore/1219_loop/readback.md) 的 9 次短训只迁走第 48 步。两批共保留本地起点与终点 52 份，另保留睿钧的三份原始权重。
- 有验收清单的早期网格、合成对照和评估数组按文件归档。清单能证明文件由哪次实验产出，不能据此断定每个文件都被后续分析读过。缺少完成证明的 R15、N11u 等未批量迁移。

## 清理明细

| 内容 | 索引分组 | 文件数 | 路径净减 GB |
|---|---|---:|---:|
| 1216 远程训练权重 | CE16-model | 1,667 | 141.319 |
| 1217 远程训练权重 | UM17-model | 3,973 | 99.445 |
| 1216 专家网格搜索 | CE16-grid | 6,153 | 45.069 |
| MoE 较早的实验终点 | MoE-final | 549 | 43.268 |
| MoE 混训结束点 | MoE-mix | 542 | 42.717 |
| 1217 U-Net 网格搜索 | UM17-grid | 7,444 | 36.490 |
| 合成任务训练终点 | Synthetic | 7,778 | 34.564 |
| 1216 远程评估数组 | CE16-arrays | 810 | 23.355 |
| E62 三份终点 | E62 | 3 | 18.292 |
| 1216 逐文档评估数组 | CE16-summary | 10 | 13.516 |
| 1217 远程评估数组 | UM17-arrays | 1,678 | 9.262 |
| 1216 分析缓存 | CE16-factor | 680 | 8.028 |
| 带引用或需恢复的 smoke 文件 | Smoke-ref | 802 | 7.775 |
| Loop 与对照的中间点 | Loop | 64 | 5.650 |
| 1217 分析缓存 | UM17-analysis | 68 | 4.958 |
| 直接删除的可再生 smoke 产物 | Smoke-test | 696 | 2.547 |

在实验目录按 smoke 标识核对本地权重及数组。直接删掉的文件见[删除回执](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/deleted.jsonl)。有引用或涉及资产检测的文件保存在 AOSS，原路径可读。既有的 88 条去重链接已复核。保留配置、日志、指标、输入、工具和既有云端归档。

## 原路径与恢复

[逐文件索引](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/index.tsv) 包含原路径、AOSS 路径、SHA-256、占位和恢复命令。AOSS 目录为 `/mnt/bucket/exp_backup/mig-archive-20261109/approved-20261219T1008Z-loop`。挂载到 `/mnt/bucket` 时，可直接从原路径读取。写入或续训前先用文件旁的 `.AOSS_ARCHIVED.json` 中的 `restore_command` 恢复本地实体。去掉 `--apply` 可以预检。未挂载 AOSS 的计算节点请先在能挂载的机器上恢复到共享 AFS。

上传时逐文件核对源 SHA-256，完整读回目标并校验，通过原路径试读，再释放本地副本。文件系统创建硬链接会改变修改时间。首次切换因此暂停，60 个本地文件复核后继续。完成后复核所有新链接、占位、清单与回执，抽取每组做[恢复预检](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/dryrun.json)。[63 个保留文件](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/retained.json) 的哈希及文件身份通过复查，[1,127 个资产](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/assets-after.json) 均可访问。未执行训练恢复测试。

范围限本机可见进程与 [share-space 个人最近 500 条作业](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/job-history.jsonl)。[P12 工作区查询](/data/250010109/storage_cleanup_manifests/approved-20261219T1008Z-loop/jobs.log) 不可用，无法确认该平台占用及所有 ACP 节点挂载。维护范围不含聊天备份、共享数据、其他研究方向的正式权重和既有 AOSS 对象。
