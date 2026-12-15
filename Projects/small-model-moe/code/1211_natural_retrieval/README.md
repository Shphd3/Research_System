# 32 位置自然语言合成检索

在此目录使用 PyTorch、NumPy 和 Matplotlib。冻结编码调用项目已有 Qwen3 Base 原生加载器和暂存的 Transformers 4.53.3。严格资产 ID 为 model_qwen3_0p6b_base。记录、查询范数为 32。正交表使用匹配的语义标签和交互特征。两个编码器条件进入相同检索模块。

~~~bash
run_e04=/data/250010109/MoE_Router/experiments/1211_natural_retrieval
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python data.py --out "$run_e04/data"
python train.py calibrate --out "$run_e04/train"
python train.py warmup --data "$run_e04/data" --out "$run_e04/train" --representation natural
python train.py warmup --data "$run_e04/data" --out "$run_e04/train" --representation orthogonal
~~~

公共预训练写出 final.pt。通过开发门槛且长尾仍有学习空间时写出 accepted.pt。使用受控数据与完整 QKV 前向。数值复核使用下列命令。风险核验会生成新的独立码。

~~~bash
python verify.py --data "$run_e04/data" --out "$run_e04/verify_natural.json"
python verify.py --data "$run_e04/data" --out "$run_e04/verify_orthogonal.json" --representation orthogonal
python train.py continue --data "$run_e04/data" --out "$run_e04/train" --representation orthogonal --optimizer SGD --resume
python train.py continue --data "$run_e04/data" --out "$run_e04/train" --representation orthogonal --optimizer AdamW --resume
~~~

诊断默认在开发模板并以独立样本流分开拟合、更新和评价。未满足公共门槛的自然语言结果标记为开发诊断。

~~~bash
python diagnostics.py --device cpu --data "$run_e04/data" --checkpoint "$run_e04/train/warmup/natural/final.pt" --checkpoint-status development_unqualified --out "$run_e04/diagnostics/natural" --tail-fractions .02 .05 .20
python diagnostics.py --device cpu --data "$run_e04/data" --checkpoint "$run_e04/train/warmup/orthogonal/accepted.pt" --representation orthogonal --out "$run_e04/diagnostics/orthogonal" --tail-fractions .02 .05 .20
~~~

正式训练的 test 端点和改写读取路径由冻结检查点决定。训练日志与样本数沿预算记录。前向 MAC 是名义矩阵量，TFLOP 或耗时按运行记录单列。figure 脚本使用 verify.py 的配对模板 JSON。snapshot_replay.py 计算正式正交优化轨迹第 64 步的机制诊断。
