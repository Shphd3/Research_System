"""Check every locked E05 architecture field against its requested value."""
import csv,json
from pathlib import Path
here=Path(__file__).resolve().parent
cfg=json.loads((here/"configs/a0_8l_mid_split_hier_qo_submit.json").read_text())
targets=[2,3,4,5];steps=cfg["training"]["max_steps"]
gate=min(1000,max(200,int(.15*steps)))
want={
 "model.split_attention.enabled":True,"model.split_attention.target_layers":targets,
 "model.split_attention.fusion":"smooth_gate","model.split_attention.gamma_init":.1,
 "model.split_attention.per_head_gate":False,"model.split_attention.alpha_res":1.0,
 "model.shared_kv_pool.enabled":False,
 "model.hier_qo_experts.enabled":True,"model.hier_qo_experts.target_layers":targets,
 "model.hier_qo_experts.num_experts":4,"model.hier_qo_experts.rank":8,
 "model.hier_qo_experts.router_mode":"annealed_gate","model.hier_qo_experts.top_k":1,
 "model.hier_qo_experts.temperature_start":2.,"model.hier_qo_experts.temperature_end":.5,
 "model.hier_qo_experts.anneal_steps":gate,"model.hier_qo_experts.hard_after_steps":gate,
 "model.hier_qo_experts.ortho_loss_weight":.0001,"model.hier_qo_experts.load_balance_weight":.01,
 "rankone.enabled":True,"rankone.target_layers":targets,
 "rankone.target_suffixes":["self_attn."+n+"_proj" for n in ("q","k","v","o")],
 "rankone.forward_mode":"factorized","rankone.geometry_step_mode":"grouped",
 "rankone.expert_mutual_orthogonality":False,"rankone.expert_scale_mode":"fixed_at_extraction",
 "rankone.strategy":"direction_stability","rankone.step0_check":False,"rankone.find_unused_parameters":True,
 "spectral_monitor.enabled":True,"spectral_monitor.interval":250,"training.architecture_metrics":False}
rows=[]
for key,exp in want.items():
    actual=cfg
    for part in key.split("."):actual=actual[part]
    assert actual==exp,(key,actual,exp)
    baseline="关闭" if key.endswith(".enabled") else "无此新增组件"
    rows.append([key,baseline,json.dumps(actual,ensure_ascii=False),"与研究者锁定值一致"])
d=cfg['rankone']['direction_stability']
first=d["phase_offset_steps"]+d["required_consecutive_windows"]*d["interval_steps"]
assert .15<=first/steps<=.25
rows.append(["rankone first eligible step","无此新增组件",str(first),f"占总步数 {first/steps:.2%}，需满足阈值 0.99"])
with (here/"audit/locked_architecture.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["字段","A0","本次","核对"]);w.writerows(rows)
