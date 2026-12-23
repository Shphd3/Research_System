# 长尾学习中的更新保留和专家分离

[暂停时的一页结论](stage_summary.md) · [从 V5 到 E146 的实验索引](stage_evidence.md) · [验收与恢复点](stage_evidence.md#pause)

## 分层学习动力学

[前一日的完整研究页](../../1219/moe_matching/dynamics/index.html) · [问题与实验记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e110audit)

[第 32 步写入在各层的恢复量](dynamics/layer_protect.png) · [SVG](dynamics/layer_protect.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e111layers)。方点和圆点分别对应早写入和晚写入。各层单独回填。

[保住绑定和选对答案的差异](dynamics/binding_loss.png) · [SVG](dynamics/binding_loss.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e112-out)。下方将实际正确词损失拆成对内选择与词对总概率两项。

[真实搭配的跨篇学习与模块干预](dynamics/natural_transfer.png) · [SVG](dynamics/natural_transfer.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e118-out)。左图按同答案配对看后续训练曲线，右图移除两臂参数差。

[偏好相同的特征是否适合共同更新](dynamics/sae_update.png) · [SVG](dynamics/sae_update.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e117-out)。每列是供体偏好，每行是另一篇文章的受体偏好。带框的对角格表示两者相同。

[固定末词的跨篇迁移与计算路径](dynamics/attention_read_write.png) · [SVG](dynamics/attention_read_write.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e126-out)。左边看换词后优势怎样变向，右边区分传递线索与存储关联。

[低频搭配的旧组变化与首次曝光](dynamics/fresh_exposure.png) · [SVG](dynamics/fresh_exposure.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e130-dev)。左图越低越好。右图正数表示在首次曝光的区间内，共享输出层标尺一方少学。

[E136 真实学习反馈与跨篇迁移](dynamics/update_feedback.png) · [SVG](dynamics/update_feedback.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e136-out)。横轴表示相对同一位置各组更新均值的降损。左侧即时，右侧继续学习 32 批。每条均使用另一篇文章测。

[同位持久与跨篇分发的差异](dynamics/feedback_transfer.png) · [SVG](dynamics/feedback_transfer.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e141-out)。E139 同概率替代词及 E141 留出文档比较，正值表示降损。
