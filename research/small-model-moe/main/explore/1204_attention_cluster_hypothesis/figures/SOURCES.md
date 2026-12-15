# SAE 簇图件来源

冻结输入在 `/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/`。图件和表在项目内，复画通过同级目录。

总图逐项读取备查目录的 04_frequency_fit.csv、05_overlap_pair_summary.csv 和 06_attention_common_dominance.csv。

| 图件 | 用途 | SHA256（PDF） | SHA256（PNG） |
|---|---|---|---|
| [01_effective_dimension](sae_cluster_paper_figures/01_effective_dimension.pdf) | 原展示图与原逐图统计 | `0129b6fbb3a787931ebfbcd5cdba6d37e0c72d11aa4262cea08ee42334d25f5c` | `8cc6493f5eaafed2709b70de609b40037346506c004525a35bfc95aad695d31a` |
| [02_cluster_overlap](sae_cluster_paper_figures/02_cluster_overlap.pdf) | 原展示图与原逐图统计 | `3907566a8825002625d065fe464b746d267c7495901faf3a403462562e383a80` | `2728c959bdc5c95934ebfb87b764019f518925bca346395dfef93ca6a3ef7167` |
| [03_cluster_frequency_zipf](sae_cluster_paper_figures/03_cluster_frequency_zipf.pdf) | 原展示图与原逐图统计 | `0fe5830fbeb441e6afd9704ed1c1e84d800dec6cb57969dfd1ede47b841ae2bc` | `03c411b501d0fa156cd8d950fefe1a0babd43909454afc5a756c20bd66fedcab` |
| [04_energy_dominant_frequency](sae_cluster_supplement_figures/04_energy_dominant_frequency.pdf) | 能量口径与冻结打分补测 | `5d5f1e081b32734231491c58f6dbdd02d9369a86bd5c279eba1126cbd898ad19` | `0df1c4fbe13e8ea654f396061c565173207b5c28dad2d6bdb9dbce346d9b92c8` |
| [05_energy_dominant_overlap](sae_cluster_supplement_figures/05_energy_dominant_overlap.pdf) | 能量口径与冻结打分补测 | `c6883b65b6e76167cd0db13c220b7734618217667ec31c9acd1a7e64c8989add` | `bf260da5e57693445ddb8d500a5a02aec3a119a9026292ee4e2bdaccc6400ecf` |
| [06_attention_common_dominance](sae_cluster_supplement_figures/06_attention_common_dominance.pdf) | 能量口径与冻结打分补测 | `ac27761d93d6d433c2403d0267c992ded570446df8f2350bf9b2d43164758261` | `19fb8e18db732bfd4ef0f856901e29632e364e5c8c65e0cf03ac26797484a097` |
| [sae_cluster_readout](sae_cluster_readout.pdf) | 供汇报的精简总图 | `cb8918f7a09d84671318cc3bc3adf4c282ec16f3ed321e089ae30adc1147394a` | `e5a9575f4a51b4af898c6a2518f27b7965953714d02ae660cde07f7af98ef4fa` |

[总图复画脚本](../../../../../../Projects/small-model-moe/code/1204_attention_cluster_hypothesis/render_readout.py)
