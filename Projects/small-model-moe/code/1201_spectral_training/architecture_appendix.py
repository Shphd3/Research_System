"""Render the numerical verification and same-device compute audit accompanying doc 02."""
import csv
import json
from pathlib import Path
from train_split import ROOT


def read(path):return json.loads(path.read_text())


def main():
    dest=ROOT/'split_analysis'
    fp=read(dest/'parameter_inventory.json')['arms'];init=read(dest/'spectral_initialization.json')
    eq=read(ROOT/'verification_reserved'/'equivalence.json')['errors'] if (ROOT/'verification_reserved'/'equivalence.json').exists() else read(ROOT/'verify'/'equivalence.json')['errors']
    costs=read(dest/'matched_training_cost.json')
    lines=['# 架构实现与计算开销','',
        'Qwen3-0.6B-Base 共 28 层。仅替换从零计数的第 13 层，对 16 个 Q 头及各 8 个 K、V 头的 128 × 1,024 矩阵分别计算 FP32 SVD。32 个矩阵的数值秩均为 128。','',
        '| 原参数空间 | 排名前 8 的方向能量 | 打平后相同 8 个方向能量 |',
        '|---|---:|---:|']
    for f in 'qkv':
        lines.append(f"| {f.upper()} | {init[f]['native_top8_energy']:.2%} | {init[f]['flat_top8_energy']:.2%} |")
    lines.extend(['','两路独立执行原 Q/K 的归一化、RoPE、分组因果注意力；两路 V 读出相加后经原输出投影写回。A 保留原投影，B 按奇异值排序分成 8/120 两路，C 再把每个有效奇异值打平至均方根。D 将打平后的奇异三元组按固定种子随机分至两路。每组仅更新 32 个秩 4 的 Q/K/V 增量。','',
        f"浮点 32 位下，将 B 的两块在线性投影后求和再走原生单路注意力，与 Hugging Face 原生 Qwen 核对，最大逐头权重相对误差 {eq['per_head_weight_worst']:.2e}，L13 写回误差 {eq['recombined_layer_write']:.2e}，答案位全词表误差 {eq['recombined_final_logits']:.2e}。拆分前缀不变性误差 {eq['prefix_invariance_split']:.2e}。相对误差排错线为 1e−4。",
        '','| 架构 | 存储参数标量 | 答案位置活跃标量（含全词表） | 训练参数 | 每秒输入词元 | 训练峰值显存（GiB） |',
        '|---|---:|---:|---:|---:|---:|'])
    for c in sorted(costs['metrics'],key=lambda row:row['arm']):
        a=c['arm'];p=fp[a]
        lines.append(f"| {a} | {p['resident_model_scalars']:,} | {p['active_at_last_position_including_full_vocab_readout']:,} | {p['trainable_scalars']:,} | {c['nonpadding_input_tokens_per_s']:,.0f} | {c['peak_gpu_gib']:.2f} |")
    lines.extend(['',f"成本在同一张 {costs['gpu']} 上按 {costs['sequential_order']} 顺序测量。每批 32 道、每题 32 个输入词元，从种子 17 的最终检查点载入，每组预热 8 次，再计时 40 次完整前向、反传和零学习率 AdamW 更新。结果刻画这次固定配置的一次计时。","",
        '实际主训练每个种子的真实吞吐、设备和显存见 runs.csv；初始 32 个验证样本的答案位置写回范数见 initial_write_norms.csv。源 checkpoint 为 596,049,920 个标量，词嵌入与输出词表矩阵共享。分路实现保留原 QKV 缓存，另保存两套全宽冻结参数。','',
        '[训练和题级配对结果](architecture_results.md) · [最终答案投影精度审计](readout_precision.md) · [Wikipedia 九个粗细类组合的泛化复核](wikipedia_generalization.md)',''])
    (dest/'architecture_implementation.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
