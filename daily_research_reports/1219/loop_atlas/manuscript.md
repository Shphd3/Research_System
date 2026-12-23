# What Should a Looped Transformer Remember Between Writes?

## Abstract

A language model can query a prefix more often than it rewrites that prefix. This leaves two choices even after the write schedule has been fixed. Which values from earlier iterations should remain available at a token position, and what predicts the cost of sharing information across positions? We study these questions in separate controlled settings. In paired ten-iteration mixture-of-experts runs with five writes and a direct path to initial values, mixing values from multiple writes lowers validation negative log-likelihood by 0.0203 nats per target on average over three seeds relative to reading the latest value on the main path. In a separate frozen six-iteration model family, sharing part of the value representation across contiguous positions preserves the original predictive distribution better than interleaved sharing. Its effect on observed targets changes sign between article continuations and summaries in two disjoint document samples. These results motivate cost estimates that specify the retained content and evaluation distribution. The experiments do not establish an optimal write schedule or a deployment speedup.

## 1  Introduction

Consider a decoder that has finished writing keys and values after its seventh attention call. Three calls remain. Each can ask a new question about the prefix, even though the memory it reads stays fixed. Suppose an earlier call represented a name faithfully and a later call associated that name with a particular object. A new query might locate the right mention and still recover too little information to identify the object. What should the last write preserve to support those later reads?

Prior work already addresses important parts of this question. Recurrent KV Replay trains selected iterations to write and the remaining iterations to read with fresh queries [[1](https://arxiv.org/abs/2611.19446)]. Depth-Attention combines values at a fixed position before attending across the sequence, including in a three-loop model [[17](https://arxiv.org/abs/2606.05014)]. Depth Hybrid Attention extends this idea to execution-depth anchors in recurrent hybrid models [[16](https://arxiv.org/abs/2612.09634)]. Token-Anchored Latent Attention separates token-derived information from stage-specific refinements [[18](https://arxiv.org/abs/2611.39694)]. LoopKV instead profiles trained models to allocate precision or share storage across loops [[22](https://arxiv.org/abs/2611.04137)]. These designs differ in which histories they expose to the reader, even when they achieve similar reductions in stored state.

We study a narrower comparison. At a fixed sparse write schedule, does interpolation across values remain useful when the reader already has direct access to the initial value? We distinguish the set of iterations that produce new states from the set of values available at each write. This distinction also specifies a controlled baseline. If the control loses its direct path to the first value, a gain from mixing could be explained by access to token identity alone [[21](https://arxiv.org/abs/2606.02780), [19](https://arxiv.org/abs/2605.03953)].

We use a reduced-width implementation of Hengjie Cao’s V6 architecture. We train width-160 mixture-of-experts decoders for 16,744,448 next-token targets per run. The models execute ten attention calls and refresh keys and values at calls 0, 1, 2, 4 and 6. At each write, one model learns a distribution over the raw values produced so far at the same position. Its paired control uses the latest value on that branch. Both use the latest keys and retain the separate initial-value branch. Mixing reduces validation negative log-likelihood by 0.0203 nats per target on average, with the same direction across three paired seeds. With the latest-value rule, refreshing every call reduces the mean loss by 0.0032 nats relative to five writes, with one pair favoring the sparse schedule. These three conditions estimate two conditional effects. The interaction requires a fourth condition.

A second experiment asks how to evaluate information loss once a prefix has been stored. We hold positions and keys fixed and encode a subset of value coordinates jointly across positions in a separate six-iteration model family. For each article prefix we evaluate both a continuation and a reference summary. On 512 additional articles, sharing within contiguous groups yields lower mean loss than interleaved sharing on continuation targets 2–16 and higher mean loss on summary targets 2–16. The between-task difference in the two advantages is 0.000247 nats per target, with a paired document interval of [0.000151, 0.000342]. Contiguous sharing better preserves the original distribution in both tasks.

Our evidence identifies two limitations of common comparisons. A write count leaves the content exposed to the reader unspecified. A reconstruction criterion can rank two encodings differently from observed-target loss. The comparison concerns equal write counts. Its two branches need not have the same live memory footprint or arithmetic cost. We report these findings separately because the interventions act on different axes and different models. Neither experiment uses future targets to choose a deployable cache policy.

## 2  Related work

### 2.1  Which computations create memory?

Cross-Layer Attention reuses keys and values within layer groups, while YOCO supplies a shared memory to a later cross-decoder [[3](https://arxiv.org/abs/2405.12981), [5](https://arxiv.org/abs/2405.05254)]. Recurrent KV Replay places the corresponding decision on the recurrence axis [[1](https://arxiv.org/abs/2611.19446)]. The distinction matters for evaluation. Repeated use of one weight matrix does not imply identical states, whereas reusing a stored tensor forces equality at every read. Replay also reports a large penalty for mismatched training and evaluation strides. Stochastic KV routing explicitly trains for multiple possible sharing patterns [[4](https://arxiv.org/abs/2604.22782)]. A frozen intervention therefore measures dependence on a particular history. A model trained with that history removed can learn another solution.

Looped causal encoder-decoder designs place repeated computation on opposite sides of the shared memory [[10](https://arxiv.org/abs/2611.13378), [11](https://arxiv.org/abs/2612.07005)]. Repeating the encoder can refine the representation that all readers access. Repeating the decoder can reduce resident parameter traffic in a disaggregated serving system. LPT shows that gradients from later readers into shared memory can matter even under a fixed forward rule [[2](https://arxiv.org/abs/2610.02383)]. This observation motivates a separate training-side control for the gradient path through a stored value.

### 2.2  What survives a write?

Value Residual Learning, SATFormer and Bank of Values preserve access to early or context-free information through different parameterizations [[23](https://arxiv.org/abs/2410.17897), [19](https://arxiv.org/abs/2605.03953), [21](https://arxiv.org/abs/2606.02780)]. FusedKV additionally separates the sources of keys and values [[20](https://arxiv.org/abs/2512.03870)]. Depth-Attention and Depth Hybrid Attention use queries and depth keys to mix earlier depth-mixed values with the current value [[17](https://arxiv.org/abs/2606.05014), [16](https://arxiv.org/abs/2612.09634)]. In the architecture studied here a learned source-position map scores raw value slots only at a write. At the receiving position a second gate combines two normalized reads that share one sequence attention map. This second path makes the latest-value control informative even when token identity is useful. It also makes a two-source learned mixture a critical remaining control.

Depth-wise mixing can occur before projection. Attention Residuals selects earlier hidden representations, while WhiteMatter forms channels using separate mixtures for keys and values [[24](https://arxiv.org/abs/2603.15031), [34](https://arxiv.org/abs/2608.18486)]. A gain from mixing projected values can thus depend on the residual bypass available to the writer. Matching these bypasses and the normalization of the reader is necessary to attribute a difference to the source bank.

### 2.3  Compression axes and future queries

Looped Latent Attention compresses trajectories across recurrent calls. DLA stores an across-loop mean and compact contrasts, and LoopKV allocates precision using profiled sensitivity [[27](https://arxiv.org/abs/2607.15456), [28](https://arxiv.org/abs/2612.02990), [22](https://arxiv.org/abs/2611.04137)]. Such approaches may reconstruct loop-specific states that an intermittent writer never produced. Equality of persistent cache size does not imply equality of prefill projections, temporary storage or memory traffic.

A separate family of approaches reduces the number of positions accessed. AsymKV makes explicit the conditions under which merged keys permit equivalent value aggregation. SemantiCache groups positions using boundaries and clustering, while RefineKV selectively expands clusters according to query-specific error estimates [[38](https://arxiv.org/abs/2506.05410), [39](https://arxiv.org/abs/2603.14303), [37](https://arxiv.org/abs/2611.28171)]. Native Sparse Attention and DeepSeek-V4 incorporate coarse summaries and fine local information into attention itself [[44](https://arxiv.org/abs/2502.11089), [45](https://arxiv.org/abs/2606.19348)]. Our coordinate-sharing experiment retains all 256 addresses. This isolates a content intervention from changes in the softmax denominator. It leaves the efficiency of actually merging addresses open.

### 2.4  Where should fine detail remain available?

Hourglass and H-Net change sequence resolution inside a model [[54](https://arxiv.org/abs/2110.13711), [53](https://arxiv.org/abs/2507.07955)]. The Byte Latent Transformer uses local cross-attention to construct a patch representation from its own bytes [[36](https://arxiv.org/abs/2412.09871)]. LatentLoop compares compression at different visits to a shared block and finds an advantage for compressing the first visit in its matched comparison [[35](https://arxiv.org/abs/2610.19975)]. These studies motivate separating three choices in a proposed deep-to-shallow read. One chooses the resolution, one constructs a query for each group, and one determines which shallow positions are visible. A test of correspondence needs an equally sized misaligned group and a pooling control. A loss under misalignment alone does not establish that the aligned mechanism improves over pooling.

### 2.5  Repeated computation and expert choice

Foil, Tying the Loop, MoRE and LOOM explore which attention, router and expert parameters should vary across depth [[56](https://arxiv.org/abs/2609.35751), [59](https://arxiv.org/abs/2606.16825), [60](https://arxiv.org/abs/2609.18176), [57](https://arxiv.org/abs/2610.01153)]. ELR reports that replaying first-loop expert choices on updated states has a small but measurable validation cost despite substantial changes in native expert identities [[58](https://arxiv.org/abs/2610.12582)]. RMoE and MCF-MOE provide routes for carrying prior computation into the next choice [[66](https://arxiv.org/abs/2408.06793), [67](https://arxiv.org/abs/2607.16427)]. UniF-MoE couples shared computation to the remaining expert budget [[72](https://arxiv.org/abs/2608.10392)]. Spectral-Decoupled MoE separates shared and expert-specific updates. MH-MoE addresses collisions between feature compositions via head-wise routing [[73](https://arxiv.org/abs/2602.12556), [85](https://arxiv.org/abs/2602.12587)]. These mechanisms motivate testing whether a change in the memory read affects the next prediction through expert selection or through the inputs to experts that remain selected. Route replay holds the former fixed while allowing the latter to vary.

### 2.6  What counts as learning a rare fact?

Hierarchical memories allocate capacity using an external hierarchy, while work on factual acquisition distinguishes immediate gain from retention after intervening updates [[70](https://arxiv.org/abs/2510.02375), [90](https://arxiv.org/abs/2406.11813)]. Entity-binding interventions and controlled property induction test whether a model can transfer a relation to the right instance [[88](https://arxiv.org/abs/2310.17191), [89](https://arxiv.org/abs/2610.15836)]. Together they motivate evaluating first encounters, repeated pairs and new pairings separately. A model can improve on familiar pairs through retrieval while failing to use an old relation with a new partner.

## Scope of the evidence

The training contrast uses three paired seeds and a short training horizon. The observation that a width-64 pilot did not consistently rank the same variants limits extrapolation. The paired interval for compression resamples documents for a fixed set of checkpoints. The two continuations differ both in teacher-forced inputs and in targets. The estimated interaction cannot identify an isolated query effect or establish semantic equivalence. The two experiments do not establish a single mechanism shared across architectures. All numerical comparisons to prior work refer to the authors' own settings.

## References cited in this draft

[1] Lucia Licakova, Niklas Schmidinger, Lukas Hauzenberger, Sebastian Böck, Sepp Hochreiter. [Architectures and KV Replay for Depth-Recurrent Language Models](https://arxiv.org/abs/2611.19446). 14 Nov 2026.

[2] Giovanni Monea, Keshav Ramji, Yousef El-Kurdi, Luis A. Lastras, Yoav Artzi, Nathan Godey, Ramón Fernandez Astudillo. [The Surprising Effectiveness of Shared Memory in Looped Transformers](https://arxiv.org/abs/2610.02383). 1 Oct 2026.

[3] William Brandon, Mayank Mishra, Aniruddha Nrusimha, Rameswar Panda, Jonathan Ragan Kelly. [Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981). 21 May 2024.

[4] Anastasiia Filippova, David Grangier, Marco Cuturi, João Monteiro. [Stochastic KV Routing: Enabling Adaptive Depth-Wise Cache Sharing](https://arxiv.org/abs/2604.22782). 3 Apr 2026.

[5] Yutao Sun, Li Dong, Yi Zhu, Shaohan Huang, Wenhui Wang, Shuming Ma, Quanlu Zhang, Jianyong Wang, Furu Wei. [You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254). 8 May 2024.

[10] Jiaqi Leng, Minshen Zhang, Zhaofeng Sun, Yu-Yang Qian, Peng Zhao, Hao Zhang. [Looping Deeper Without Growing the KV Cache: Recurrent Depth for Causal Encoder-Decoders](https://arxiv.org/abs/2611.13378). 9 Nov 2026.

[11] Xinyu Nan, Zinan Wang, He Huang, Zhiyuan Lin, Zhenzhe Sun, Peng Geng. [CED-Loop: Depth Looping for Memory-Bound Decoder Inference](https://arxiv.org/abs/2612.07005). 4 Dec 2026.

[16] Ziyao Xu, Yanxi Xie, Yanzipeng Gao, Tao Gu, Chen Yang, Zongchao Chen, Ran Le, Yang Song, Tao Zhang, Houfeng Wang. [Depth Hybrid Attention](https://arxiv.org/abs/2612.09634). 6 Dec 2026.

[17] Boyi Zeng, Yiqin Hao, Zitong Wang, Shixiang Song, He Li, Feichen Song, Yifan Liu, Ziwei He, Xinbing Wang, Zhouhan Lin. [Depth-Attention: Cross-Layer Value Mixing for Language Models](https://arxiv.org/abs/2606.05014). 3 Jun 2026.

[18] Dehong Zheng, Tong Zhu, Yunkai Chai, Xiaoyang Chen, Zefeng He, Zhe Xu, Xuyang Hu, Xinyu Zhang, Zongliang Wu, Zhongzhi Zhang, Yun Luo, Yafu Li, Yu Cheng. [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://arxiv.org/abs/2611.39694). 29 Nov 2026.

[19] Skye Gunasekaran, Téa Wright, Rui-Jie Zhu, Jason Eshraghian. [SATFormer: Learning When to Use Early Value Residuals in Transformers](https://arxiv.org/abs/2605.03953). 5 May 2026.

[20] Hongzhan Lin, Zhiqi Bai, Xinmiao Zhang, Sen Yang, Xiang Li, Siran Yang, Yunlong Xu, Jiaheng Liu, Yongchi Zhao, Jiamang Wang, Yuchi Xu, Wenbo Su, Bo Zheng. [Reconstructing KV Caches with Cross-layer Fusion For Enhanced Transformers](https://arxiv.org/abs/2512.03870). 3 Dec 2025.

[21] Muyu He, Yuchen Liu, Qingya Huang, Li Zhang. [Do Value Vectors in Deep Layers Need Context from the Residual Stream?](https://arxiv.org/abs/2606.02780). 1 Jun 2026.

[22] Tianle Zhou, Yang Zhang, Tianyu Wu, Zhuohan Wang, William Nixon, Juncheng Yang. [LoopKV: Loop-Aware KV Cache Compression for Serving Looped Transformers](https://arxiv.org/abs/2611.04137). 3 Nov 2026.

[23] Zhanchao Zhou, Tianyi Wu, Zhiyun Jiang, Fares Obeid, Zhenzhong Lan. [Value Residual Learning](https://arxiv.org/abs/2410.17897). 23 Oct 2024.

[24] Kimi Team. [Attention Residuals](https://arxiv.org/abs/2603.15031). 16 Mar 2026.

[27] James O' Neill, Fergal Reid. [Looped Latent Attention: Cross-Loop KV Compression for Looped Transformers](https://arxiv.org/abs/2607.15456). 16 Jul 2026.

[28] Zhenhe Wu, Weihua He, Xinlai Kang, Yaping Jin, Haoyu Wang, Hanlin Xu, Weizhe Lin, Yonghan Dong, Yihang Lou, Xianjie Wu, Yaoyuan Wang, Jie Hu, Hanting Chen. [DLA: Decomposed Latent Attention for Looped Language Models](https://arxiv.org/abs/2612.02990). 2 Dec 2026.

[34] Wenbo Zhang, Xiang Ren. [WhiteMatter: All-to-All Cross-Layer Connections via KV Source Mixing](https://arxiv.org/abs/2608.18486). 19 Aug 2026.

[35] Zefeng He, Yunkai Chai, Xiaoyang Chen, Tong Zhu, Zongliang Wu, Yun Luo, Yafu Li, Yu Cheng. [LatentLoop: Scaling Looped MoE Models with Asymmetric Compute Allocation](https://arxiv.org/abs/2610.19975). 14 Oct 2026.

[36] Artidoro Pagnoni, Ram Pasunuru, Pedro Rodriguez, John Nguyen, Benjamin Muller, Margaret Li, Chunting Zhou, Lili Yu, Jason Weston, Luke Zettlemoyer, Gargi Ghosh, Mike Lewis, Ari Holtzman, Srinivasan Iyer. [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871). 13 Dec 2024.

[37] Kewei Lian, Jiayi Zhai, Anji Liu. [RefineKV: Query-Adaptive KV Cache Compression via Attention-Error Bounds](https://arxiv.org/abs/2611.28171). 20 Nov 2026.

[38] Wanyun Cui, Mingwei Xu. [Homogeneous Keys, Heterogeneous Values: Exploiting Local KV Cache Asymmetry for Long-Context LLMs](https://arxiv.org/abs/2506.05410). 4 Jun 2025.

[39] Shunlong Wu, Hai Lin, Shaoshen Chen, Tingwei Lu, Yongqin Zeng, Shaoxiong Zhan, Hai-Tao Zheng, Hong-Gee Kim. [SemantiCache: Efficient KV Cache Compression via Semantic Chunking and Clustered Merging](https://arxiv.org/abs/2603.14303). 15 Mar 2026.

[44] Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean Wang, Zhiping Xiao, Yuqing Wang, Chong Ruan, Ming Zhang, Wenfeng Liang, Wangding Zeng. [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089). 16 Feb 2025.

[45] DeepSeek-AI. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348). 26 Apr 2026.

[53] Sukjun Hwang, Brandon Wang, Albert Gu. [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955). 10 Jul 2025.

[54] Piotr Nawrot, Szymon Tworkowski, Michał Tyrolski, Łukasz Kaiser, Yuhuai Wu, Christian Szegedy, Henryk Michalewski. [Hierarchical Transformers Are More Efficient Language Models](https://arxiv.org/abs/2110.13711). 26 Oct 2021.

[56] Shouren Wang, Chuang Ma, Mohsen Hariri, Debargha Ganguly, Wang Yang, Xiaoqing Tong, Qianying Liu, Xiaotian Han, Vipin Chaudhary. [How to Loop MoE: Flatten the Experts, Untie the Attention](https://arxiv.org/abs/2609.35751). 28 Sep 2026.

[57] Di He, Pengxiang Li, Da Chang, Qingyan Meng, Lu Yin, Shiwei Liu. [Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts](https://arxiv.org/abs/2610.01153). 1 Oct 2026.

[58] Faisal Ladhak, Shantanu Acharya, Santiago Akle Serano, Simeng Sun, Boris Ginsburg, Krishna C Puvvada. [One Model to Loop Them All: Elastic Latent Recurrence for Language Models](https://arxiv.org/abs/2610.12582). 8 Oct 2026.

[59] Martin Jaggi. [Tying the Loop -- Tied Expert Layers in Mixture-of-Experts Language Models](https://arxiv.org/abs/2606.16825). 15 Jun 2026.

[60] Eric S. Qiu, Utku Umur Acikalin, Justin Lovelace, Christian Belardi, Arjun B. Mulchandani, Carla P. Gomes, Kilian Q. Weinberger. [MoRE: Mixture of Reused Experts](https://arxiv.org/abs/2609.18176). 16 Sep 2026.

[66] Zihan Qiu, Zeyu Huang, Shuang Cheng, Yizhi Zhou, Zili Wang, Ivan Titov, Jie Fu. [Layerwise Recurrent Router for Mixture-of-Experts](https://arxiv.org/abs/2408.06793). 13 Aug 2024.

[67] Shuhan Huang, Naifan Zhang, Yuanbo Tang, Yang Li, Wai Kin Victor Chan. [Multi-level context Modeling for consistent expert selection in Mixture-of-Experts](https://arxiv.org/abs/2607.16427). 17 Jul 2026.

[70] Hadi Pouransari, David Grangier, C Thomas, Michael Kirchhof, Oncel Tuzel. [Pretraining with hierarchical memories: separating long-tail and common knowledge](https://arxiv.org/abs/2510.02375). 29 Sep 2025.

[72] Gongli Zhang, Zhulin Liu, C. L. Philip Chen. [Share First, Route What Remains: A Unified Framework for Token-Adaptive MoE Computation](https://arxiv.org/abs/2608.10392). 11 Aug 2026.

[73] Ruijun Huang, Fang Dong, Xin Zhang, Hengjie Cao, Zhendong Huang, Anrui Chen, Jixian Zhou, Mengyi Chen, Yifeng Yang, Mingzhi Dong, Yujiang Wang, Jinlong Hou, Qin Lv, Robert P. Dick, Yuan Cheng, Fan Yang, Tun Lu, Chun Zhang, Li Shang. [SD-MoE: Spectral Decomposition for Effective Expert Specialization](https://arxiv.org/abs/2602.12556). 13 Feb 2026.

[85] Anrui Chen, Ruijun Huang, Xin Zhang, Fang Dong, Hengjie Cao, Zhendong Huang, Yifeng Yang, Mengyi Chen, Jixian Zhou, Mingzhi Dong, Yujiang Wang, Jinlong Hou, Qin Lv, Robert P. Dick, Yuan Cheng, Tun Lu, Fan Yang, Li Shang. [Multi-Head Attention as a Source of Catastrophic Forgetting in MoE Transformers](https://arxiv.org/abs/2602.12587). 13 Feb 2026.

[88] Jiahai Feng, Jacob Steinhardt. [How do Language Models Bind Entities in Context?](https://arxiv.org/abs/2310.17191). 26 Oct 2023.

[89] Jan Sobotka, Ekaterina Goliakova, Marcin Detyniecki, Antoine Bosselut, Xavier Renard. [Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](https://arxiv.org/abs/2610.15836). 11 Oct 2026.

[90] Hoyeon Chang, Jinho Park, Seonghyeon Ye, Sohee Yang, Youngkyung Seo, Du-Seong Chang, Minjoon Seo. [How Do Large Language Models Acquire Factual Knowledge During Pretraining?](https://arxiv.org/abs/2406.11813). 17 Jun 2024.
