run=/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1
code=/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1
layer=/data/250010109/dependency_packages
export PYTHONPATH="$layer/dense_baseline_torch280_cu128_py310/site-packages:$layer/hf_transformers_qwen3:$layer/h768_tensorboard_analysis_220:$run/input/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=8 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=5 MKL_NUM_THREADS=5 OMP_NUM_THREADS=5
