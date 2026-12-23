# 12 月 20 日新增 checkpoint 清理和恢复记录

北京时间 21:59，个人 AFS [清理前](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/quota-before.txt) 已用 1.5 TB，[复查](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/quota-after.txt) 已用 1.3 TB，配额 2.2 TB，按显示值估算约余 0.9 TB。平台保留一位小数。本轮按分配块计量，扣除原路径链接与占位后，[目标路径净减](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/allocation.json) **182.356 GB**。单独的审计目录约 0.033 GB，同期训练增量未抵扣。

以 12 月 19 日盘点为基准，在 `MoE_Router/experiments` 查新增的常规文件，不跟随归档链接。只处理本次增量，按 inode 去重。旧归档、聊天备份和共享输入保持原状。

| 处理范围 | 独立文件 | 净减 GB |
|---|---:|---:|
| 1217_unet_moe 的历史实验、试验和中断现场，已归档 | 1,565 | 154.922 |
| V6 旧运行恢复档 2 份及 16 个只读里程碑，已归档 | 18 | 23.628 |
| KV 小模型三臂各三次训练的起点、中点和末点，已归档 | 27 | 1.728 |
| A1 重放用的三份模型，已归档 | 3 | 1.437 |
| 1220_kv/smoke 五组独立短测，直接删除 | 25 | 0.640 |

## Loop 工作目录

- [1220_pair](/data/250010109/MoE_Router/experiments/1220_pair/d384) 下的 run_base、run_unet2 与 [1220_nomix](/data/250010109/MoE_Router/experiments/1220_nomix/d384/run_nomix) 正在训练 V7-Base、V7-Unet2、V7-NoMix。[复查时的三项任务](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/jobs-after.log) 均为 RUNNING。未改动它们的权重、恢复点、输入与运行目录内的 smoke.json 验收记录。
- [1219_v6_long](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c) 的 Mix 第 31,600 步与 Latest 第 31,700 步为最新可恢复点。保留 run_full、run_latest 下的 checkpoint.pt 及 retained_1220 中的两条硬链接。训练语料留本地。
- [1220_kv/policy30](/data/250010109/MoE_Router/experiments/1220_kv/policy30) 的[三项冻结分析](../../research/small-model-moe/main/explore/1220_policy/log.md) 已完成。第 6,000、15,259、30,518 步的 Mix 和第 30,518 步的 Latest 用来比较 L4/L6 的写入与重配、V0 的作用、合并历史位置对 K 和 V 的影响。结果、grain 数组、策略配置和[图文报告](v6_policy/index.html) 均保留。四份输入在实验结束后按[原始指纹](../../.research/runtime/1220_policy/hashes)复核并归档。
- [1217_unet_moe](../../research/small-model-moe/main/explore/1217_unet_moe/relation_updates.md) 已暂停。E70a2、E70b 的两份父模型终点仍在本地。此前中断的 E137o、E146m、E158pn、E161p 保留原路径和现场信息。归档不等于实验验收。
- [短测删除记录](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/deleted.jsonl) 含 10 份权重与配套配置、指标和 TensorBoard 文件，未上传。独立的[恢复一致性验收记录](../../.research/runtime/1220_kv/smoke_verified_audit.log) 保留。历史 smoke 清单中的原始短测路径已失效，不计入正式资产检查。

## 读取与恢复

[逐项索引](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/index.tsv) 包含 1,613 份独立 checkpoint 和 1,667 个原路径。54 对硬链接的第二条入口见 alias 列，恢复主路径后第二条入口仍指向主路径。归档目录为 `/mnt/bucket/exp_backup/mig-archive-20261109/approved-20261220T1351Z-delta`。

挂载同一 `/mnt/bucket` 时可直接读取原路径。写入或续训前，使用相邻 `.AOSS_ARCHIVED.json` 内的 restore_command 恢复实体。去掉 --apply 可预检。没有挂载的节点需先在已挂载机器恢复到共享 AFS。

逐文件上传、全量 SHA-256 回读和路径试读通过后释放本地实体。422 个[登记资产](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/assets-after.json) 可访问，12 类[恢复预检](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/dryrun.json) 已通过，未实际续训。依赖复核覆盖本机进程和 share-space 最近 500 个个人作业。[P12 工作区](/data/250010109/storage_cleanup_manifests/approved-20261220T1351Z-delta/jobs.log) 无法查询，未验证该平台的使用与挂载状态。
