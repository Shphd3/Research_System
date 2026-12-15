# Round 1 资产与接口审计

2026-11-30 UTC，本机完成冻结权重读取与 SHA256 审计。两个模型、24 层 Qwen-Scope、A22 和 E16 的注册路径通过 strict 访问检查。A17 的注册路径缺少权重文件，挂载归档中的原成员已独立通过 SHA256 校验。两套指定数据在已查本地缓存中均未找到，依赖面板的阶段暂停。[strict 访问结果](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_stage0/strict_access.json) · [47 个文件的 SHA256 与投影张量清单](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_stage0/weights_manifest.json)

## 冻结基座

层索引从零起算，权重形状按 `[out, in]` 给出。原生 PCA 的隐状态取各 block `resid_post`，位于两次残差加法完成后及最终全局 RMSNorm 前。Attention 重算取该层输入 RMSNorm 的输出，并保留原模型的 head 内 Q/K RMSNorm、RoPE 和因果掩码。

| 资产 ID | 路径 | 隐状态与 Attention 接口 |
|---|---|---|
| `model_qwen3_0p6b_base_official_a5`、`tokenizer_qwen3_0p6b_base_official_a5` | `/data/250010109/model_cache/Qwen3-0.6B-Base-official` | 28 层、宽 1,024。L9–L18 均为全注意力。16 个 Q 头、8 个 KV 头，head dim 128。`model.layers[L].self_attn` 中 Q `[2048,1024]`，K/V `[1024,1024]`，O `[1024,2048]`。 |
| `model_qwen3_0p6b_base`、`tokenizer_qwen3_0p6b_base` | `/data/share/Qwen3-0.6B-Base` | A22 的登记父模型。与 official_a5 的权重、模型配置、`tokenizer.json`、`tokenizer_config.json`、词表与 merges 逐文件 SHA256 一致。 |
| `model_qwen35_2b_base` | `/mnt/bucket/109_cache_dir/model_cache/Qwen/Qwen3.5-2B-Base` | 24 层、宽 2,048。全注意力在 L3/7/11/15/19/23。8 个 Q 头、2 个 KV 头，head dim 256。张量路径为 `model.language_model.layers[L].self_attn`。Q 与 gate 按 head 打包为 `[4096,2048]`，仅取 query 行后为 `[2048,2048]`。K/V `[512,2048]`，O `[2048,2048]`。 |

Qwen3.5-2B-Base 的 L4/8/12/16/20 均为 GatedDeltaNet 线性注意力层，仍有 `resid_post` SAE。全注意力桥接以 L11/L15 为中层，L7/L19 作深浅对照（本轮的层位选择）。全注意力的 sigmoid 输出 gate 作用于 value 汇聚之后和 `o_proj` 之前。L11/L15 的 SAE 可提供同层对照。[Transformers v5.3.0 的 Qwen3.5 实现](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L3315-L3427)

| 权重文件 | 本机重算 SHA256 |
|---|---|
| Qwen3-0.6B 两处 `model.safetensors` | `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba` |
| Qwen3.5-2B `model.safetensors-00001-of-00001.safetensors` | `928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d` |

Qwen3.5-2B 的登记版本为 `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`。两套模型的 tokenizer、配置与权重索引的文件散列见清单。本轮模型审计读取了权重和配置，整模型前向待数据门禁通过后核验。[权重清单](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_stage0/weights_manifest.json) · [资产登记](../../../../../assets/catalog.json)

## Qwen-Scope、A22 和末层补充

- **Qwen-Scope** `sae_qwenscope_qwen35_2b_base_top50`。目录 `/mnt/bucket/109_cache_dir/model_cache/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50`，登记版本 `132ea3697b591df9ee46d738aa1d528e3c6082f7`。24 个 `layer{L}.sae.pt` 均已重算 SHA256，并安全读取张量元数据。各层 FP32，`W_enc [32768,2048]`、`W_dec [2048,32768]`、偏置 `[32768]` 与 `[2048]`。取 **同编号 block 的原生 `resid_post`**，转 FP32 后用 \(h W_E^\top+b_E\)，解码用 \(zW_D^\top+b_D\)。发布示例直接取 50 个最大值，技术报告 §4.1 使用 Top-k ReLU。恢复阶段在发现集核对第 50 名是否为正，并锁定口径后再报重构和 feature 数。发布示例使用原始向量直接编码。PCA 只作用在表征与解码贡献上。[发布模型卡](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50) · [Qwen-Scope 技术报告](https://qianwen-res.oss-accelerate.aliyuncs.com/qwen-scope/Qwen_Scope.pdf) · [24 层张量清单](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_stage0/dictionary_tensor_audit.json)
- **A22** `crosscoder_qwen3_14layer_16384_bf16_a18_formal_14layer_batchtopk_a22_999997440_20261013`。文件 `/data/250010109/MoE_Router/experiments/20261012_qwen3_crosscoder/runs/formal_14layer_batchtopk_a22/checkpoint_000999997440.pt`，SHA256 `09b432e98dd7426f9ea4170809d75068a2ada2ed38c1e97d3fa18e119cd79628` 与登记一致。输入为同一 token 的 L1/3/5/7/9/11/13/15/17/19/21/23/25/27 的 `resid_post`，形状 `[N,14,1024]`。各层用冻结 TRAIN 均值和中心化向量 L2 RMS 变换，随后以保存的 TRAIN EMA 阈值生成 `[N,16384]` 共享 \(z\)。读中层 L9/11/13/15/17 时使用相应解码器与逆尺度，编码仍收齐 14 层。训练全局 BatchTopK 的目标平均 L0 是 256。[实际归一化参数](/data/250010109/MoE_Router/experiments/20261012_qwen3_crosscoder/runs/formal_14layer_batchtopk_a22/normalization.json) · [A18/A22 编解码实现](/data/250010109/MoE_Router/experiments/20261012_qwen3_crosscoder/crosscoder/batchtopk_a18.py:129)
- **E16** `sae_qwen3_0p6b_e16_layer27_final_1b`。文件 `/data/250010109/MoE_Router/experiments/20260903_a15_13_e16_dclm_final_layer_sae/runs/full-20260903T150734Z/sae_full_final.pt`，SHA256 `e4e2049aced8ba9a3b043bbb2b3308b497b7ec22f107531e37197873ee545b65` 与登记一致。读取 `model.layers[27].mlp` 的 `forward_pre_hook`，即 `post_attention_layernorm` 的输出。原生 1,024 维输入直入仿射 encoder，取正 Top32，30,000 latent。训练时 decoder 列归一化。[E16 资产与接口](../../../../../assets/qwen3_0p6b_sae_cn.md)
- **A17** `sae_a17_qwen_raw_o_proj_1b_valid_full_20261009t182142z`。登记主路径 `/data/250010109/MoE_Router/experiments/20261010_a17_raw_projection_sae/runs/full_20261009T182142Z/sae_full_final.pt` 缺失，strict 为 `PARTIAL`。挂载归档可读，已重算 `sae_full_final.pt` 成员 SHA256 `1e16759da1ef1bad953d3df1bcf641c01b81edc87ca6b56d61b32251f41ebe64` 并核对张量。原生 hook 为 L27 的 `self_attn.o_proj` 输出，位于残差加法前。保存的 SAE 为 FP32、1,024 → 30,000、ReLU Top32，输入保持原投影幅值。[归档验证及真实路径](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_stage0/dictionary_tensor_audit.json)

| Qwen-Scope 检查点 | 本机重算 SHA256 |
|---|---|
| L4 | `e44144de0e482f8ccbbc645a8a239ade3e2eabf2bd30b98650335d3cfa9c5689` |
| L8 | `aad783d496cce8c305d9c2468970577fb3574755855705f8ce07abe9e52bd92d` |
| L12 | `7bd490bf6303ff799a1cd09a5c29d8880fe3ace390cc64bc76345a900be4493d` |
| L16 | `360f25b2c6186ac862291343f449278f322179fbd76f54ba76b5a6cf3c11a942` |
| L20 | `9d38227f20ccb01245faa6e8103d0c074e297f13ec243a0cdd210af9da82cb3b` |

## 数据缓存门禁

核查范围包括项目数据资产登记、`/data/250010109/datasets`、`MoE_Router/data_sources`、`/data/share/109_cache_dir/hf_data/{hub,datasets}`、已下载文件的 URL 元数据、`/mnt/bucket/109_cache_dir/hf_data` 与挂载的数据归档。两套数据均无匹配载荷或版本，数据 SHA256 待有文件后计算。上游数据卡只用于确认字段。[缓存搜索记录](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_stage0/dataset_cache_check.json)

| 数据 | 上游接口 | 本地结果与影响 |
|---|---|---|
| `rlhf-and-friends/proofwriter` | theory 行含 `depth`、`family`、`facts`、`rules` 和 `questions`。`questions[].proof_graph[]` 包含 `tree` 与 `intermediates`。待审计落盘的 CWA/OWA、源 split、question 级深度及真实图覆盖。 | 未找到。暂停金标面板、逐步评测与真实边对照。 |
| `open-thoughts/OpenThoughts-114k` `metadata` | 包含 `problem`、`deepseek_reasoning`、`ground_truth_solution`、`domain`、`source`，代码题另有测试字段。边和步界需从保存的轨迹按规则提取。 | 未找到。暂停数学／科学／代码面板、失败定位与人工抽查。 |

[ProofWriter 数据卡](https://huggingface.co/datasets/rlhf-and-friends/proofwriter) · [OpenThoughts 数据卡](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k)

## 2026-12-01 数据采购与复检

研究者授权下载后，两套指定面板都已从上游固定版本恢复。原始分片验证文件大小和上游 LFS SHA256，面板自身再计算 SHA256。下载范围限用于本轮的三个数据分片。

| 资产 | 已核验载荷 | SHA256 |
|---|---|---|
| ProofWriter `OWA/test` | `9be2d7bac9fe776c2b9155259a907838e90cf559`，5,898,435 字节 | `03305265ef072de219cb10718366d652734bcd0e5ca615c22d3f6d726246475c` |
| OpenThoughts `metadata/train` 分片 00 | `bd093c3994fd54d2390985b66988ddf282a55eb6`，95,768,353 字节 | `dfd373528b936ce3a2d48014f84f22ed00029b8c0793d332f0b50416d9a2bbe3` |
| OpenThoughts `metadata/train` 分片 11 | 同修订，287,053,647 字节 | `c70148144091b97b90e933a174412919b983dc84626eba1399d77b37866b8d10` |
| ProofWriter 固定面板 | 150 题，90 发现、60 留出 | `28158779ec6faeb417e0ee61f3ffc0c5db1d45d8903d8dca6bfcf9ace7d9e6d9` |
| OpenThoughts 固定面板 | 30 条，15 发现、15 留出 | `851aae7fadff62944d8a1b8f64040de6ec5843dfa3c910385bafb716e4018d53` |

[ProofWriter 面板与路径清单](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_data/proofwriter/manifest.json) · [ProofWriter strict 回执](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_data/proofwriter/access.json) · [OpenThoughts 面板与路径清单](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_openthoughts/panel_manifest.json) · [OpenThoughts strict 回执](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_openthoughts/strict_access.json)

## 2026-12-01 小于 1B 的逐层 SAE 查找

Qwen-Scope 发布清单中最小的基座是 Qwen3-1.7B-Base，覆盖 28 层。官方组内未见 Qwen3-0.6B 和 Qwen3.5-0.8B 的逐层权重。以下是按模型卡、训练配置和文件树查到的社区候选，层索引从零起算。[Qwen-Scope 官方集合](https://huggingface.co/collections/Qwen/qwen-scope) · [技术报告表 1](https://qianwen-res.oss-accelerate.aliyuncs.com/qwen-scope/Qwen_Scope.pdf)

| 基座与训练版本 | 可查到的 SAE | 本轮接口相关性 |
|---|---|---|
| Qwen3-0.6B-Base，0.596B | Solshine 的 block 后残差 L14/L21，Top32，宽 4,096 | 公开配置指向本轮同名 Base。每层训练约 3,000–6,000 个向量，来自 50 道 trivia 的三种模板，留出重构待验。L14 在本轮 0.6B 的层扫描内。[模型卡](https://huggingface.co/Solshine/deception-v4-saes-qwen3-0p6b-base-v4mixed) |
| Qwen3-0.6B 后训练版 | gzxiong 的 L0–L27 block SAE，Top16。juiceb0xc0de 的 L0–L27 JumpReLU，目标平均 L0=50 | 两者的训练父模型声明为 `Qwen/Qwen3-0.6B`，可作为另一个后训练模型的全层资源。当前 0.6B-Base 应按自身层和模型 revision 核验匹配。[gzxiong 训练配置](https://huggingface.co/gzxiong/sae-qwen3-0.6b/blob/main/config.json) · [JumpReLU 发布](https://huggingface.co/datasets/juiceb0xc0de/qwen3-0.6b-SAE-v2.0) |
| Qwen3.5-0.8B-Base，Hub checkpoint 张量共 0.873B | Decode Research 的 L5/L11/L17，各 65,536 latent，Matryoshka BatchTopK 训练，JumpReLU 导出 | L11 的配置绑定到同名 Base 与 `model.layers.11`，输入维度 1,024。训练配置未钉定父 revision。24 个文本层中，L11 有全 Attention，L5/L17 是 GatedDeltaNet。可在同一中层核对 SAE 与 softmax 边读数。[SAE 发布](https://huggingface.co/decoderesearch/qwen-3.5-saes) · [L11 训练配置](https://huggingface.co/decoderesearch/qwen-3.5-saes/blob/3a67187f0082a25634aa959092bb834957aeda02/qwen-3.5-0.8b-base/btk-mat-layer-11-k-100/runner_cfg.json) · [基座配置](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/main/config.json) |
| Qwen3.5-0.8B 后训练版 | StateScope 有 L0–L23 的分组稀疏残差字典 | 分组字典每组 4 维，覆盖 `resid_mid` 和 `resid_post`，另有 MLP transcoder。[StateScope 发布](https://huggingface.co/mconcat/statescope-qwen3.5-0.8b) |
| Qwen2.5-0.5B | Base 有社区 L9、L19 残差 SAE，Instruct 有一套 L16–L22 | 两个 Base 层来自不同发布方、训练数据和字典训练规格，可作独立点检验。[Base L9](https://huggingface.co/legible-weights/sae-qwen2.5-0.5b-l9) · [Base L19](https://huggingface.co/KathirKs/qwen2.5-0.5b-l19-sae-jumprelu-8x) · [Instruct L16–22](https://huggingface.co/HuggingAnalist/sae-qwen2.5-0.5B-res) |
| Qwen2-0.5B | chanind 的 L0–L11 残差 SAE | 每层保留独立 `hook_resid_post` 字典，覆盖前 12 层。[社区发布](https://huggingface.co/chanind/sae-qwen2-0.5b-res) |

Qwen3.6 和 Qwen3.8 已公开的权重型号超过 1B。Qwen3.7 的官方发布与平台资料提供 Max 和 Plus，未查到小于 1B 的开放权重。未查到名为 Qwen3.84 的正式型号。若该写法指 Qwen3.8 与 Qwen4，Qwen4-Max 公告预告更小开源型号，当前查询未确认满足本轮条件的开放权重。[Qwen 系列官方权重入口](https://github.com/QwenLM/Qwen3.8) · [Qwen3.7 公告](https://qwen.ai/blog?id=qwen3.7) · [Qwen3.7 平台](https://qwen.ai/apiplatform) · [Qwen4-Max 公告](https://qwen.ai/blog?id=qwen4-max)

候选资产目前验证到公开接口和发布路径。用作后续测量前需在相同模型 revision 与原生 hook 上验证重构误差、实际 L0 和适用文本。
