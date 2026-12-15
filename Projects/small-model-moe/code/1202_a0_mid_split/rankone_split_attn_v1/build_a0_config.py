"""Resolve the native A0 reference and translate its training contract."""
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path("/data/250010109/MoE_Router/experiments/20261109_teacher_routing_signal_concentration")
OUTPUT = Path("/data/250010109/MoE_Router/experiments/1202_a0_mid_split")
def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ref_path = SOURCE / "runs/A0/resolved_config.json"
    resolved = json.loads(ref_path.read_text())
    r = resolved["config"]
    arm = json.loads((SOURCE / "arms/A0.yaml").read_text())
    independently_reused = SOURCE.parent / "20261109_atom_concentration_regularizer/arms/A0_reference.yaml"
    assert dict(arm,evaluation_root=str(SOURCE/"eval")) == r and json.loads(independently_reused.read_text()) == arm
    assert digest(Path(r["data_manifest_path"])) == r["data_manifest_sha256"]
    cfg = json.loads((HERE / "configs/a0_8l_yoco_hier_qo_experts.json").read_text())
    layers = [2, 3, 4, 5]
    gate_steps = min(1000, max(200, int(r["max_steps"] * 0.15)))
    cfg["run"].update(setting="a0_8l_mid_split_hier_qo", out_dir=str(OUTPUT / "runs/formal"),
                      seed=r["seed"], dtype="bfloat16", log_every=1, eval_every=r["validation_every_updates"],
                      checkpoint_every=r["checkpoint_every_updates"], keep_last_checkpoints=3)
    cfg["distributed"]["world_size"] = r["world_size"]
    m, base = cfg["model"], r["model"]
    for key in ("vocab_size","hidden_size","num_hidden_layers","intermediate_size","num_attention_heads",
                "num_key_value_heads","head_dim","rms_norm_eps","rope_theta","initializer_range"):
        m[key] = base[key]
    m["max_seq_len"] = base["max_position_embeddings"]
    m["a0_moe"] = dict(enabled=True, num_experts=base["num_experts"], top_k=base["num_experts_per_tok"],
                       bias_update_rate=base["load_bias_update_rate"])
    m["split_attention"].update(enabled=True, target_layers=layers, fusion="smooth_gate",
                                 gamma_init=0.1, per_head_gate=False, alpha_res=1.0)
    m["shared_kv_pool"] = {"enabled": False}
    m["hier_qo_experts"].update(enabled=True, target_layers=layers, num_experts=4, rank=8,
                               router_mode="annealed_gate", top_k=1, temperature_start=2.0, temperature_end=0.5,
                               hard_after_steps=gate_steps, anneal_steps=gate_steps,
                               ortho_loss_weight=0.0001, load_balance_weight=0.01)
    cfg["rankone"].update(target_layers=layers)
    cfg["rankone"]["direction_stability"].update(interval_steps=191,phase_offset_steps=190)
    cfg["data"].update(manifest=r["data_manifest_path"], sampler="ReferenceTopologyBlockSampler",
                       training_view=r["data_dir"], validation_view=r["validation_dir"])
    cfg["training"].update(max_steps=r["max_steps"], micro_batch_size=r["micro_batch_size"],
                           grad_accum_steps=r["gradient_accumulation_steps"], architecture_metrics=False,
                           recompute_split_layers=layers)
    cfg["optimizer"].update(lr=r["learning_rate"], min_lr_ratio=1.0, warmup_steps=r["warmup_steps"],
        schedule_steps=r["schedule_horizon_max_steps"], weight_decay=r["weight_decay"], beta1=r["betas"][0],
        beta2=r["betas"][1], eps=r["epsilon"], grad_clip=r["grad_clip"], fused_ordinary=r["fused_optimizer"])
    cfg["evaluation"] = dict(validation_sequences=r["validation_sequences"], micro_batch_size=r["eval_micro_batch_size"],
        batches=r["validation_sequences"] // (r["world_size"] * r["eval_micro_batch_size"]),
        at_step_zero=True, initial_validation_sequences=32, at_milestones=True, at_reference_stage_step=200,
        token_file=str(SOURCE/"data/EVAL_tokens.npy"), frozen_code_root=str(SOURCE/"data"),
        reduction="sum CE / valid targets", native_evaluator="evaluation.evaluate_features")
    cfg["spectral_monitor"] = dict(enabled=True, interval=250)
    cfg["a0_reference"] = dict(source_dir=str(SOURCE), resolved_config=str(ref_path),
         resolved_sha256=digest(ref_path), native_contract=r, initial_identity=resolved["initial_identity"])
    path = HERE / "configs/a0_8l_mid_split_hier_qo_submit.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2)+"\n")
    p = OUTPUT / "audit"; p.mkdir(exist_ok=True)
    rows=[]
    def match(name, a, b, note="相同"):
        if note=="相同" and a!=b: raise ValueError((name,a,b))
        rows.append((name,a,b,note))
    for key,a,b in [
        ("data.manifest",r["data_manifest_path"],cfg["data"]["manifest"]),("sampler","ReferenceTopologyBlockSampler",cfg["data"]["sampler"]),
        ("train window",r["unique_data_tokens"],30_000_000_000),("global valid targets/update",r["global_valid_tokens_per_update"],4*2*16*2048),
        ("valid token target",r["target_tokens"],r["milestone_tokens"][-1]),("world_size",r["world_size"],4),("seed",r["seed"],cfg["run"]["seed"]),
        ("dtype","bfloat16",cfg["run"]["dtype"]),("max_steps",r["max_steps"],cfg["training"]["max_steps"]),
        ("micro batch",r["micro_batch_size"],cfg["training"]["micro_batch_size"]),("gradient accumulation",r["gradient_accumulation_steps"],cfg["training"]["grad_accum_steps"]),
        ("LR",r["learning_rate"],cfg["optimizer"]["lr"]),("minimum/peak LR after warmup",1,cfg["optimizer"]["min_lr_ratio"]),
        ("warmup",r["warmup_steps"],cfg["optimizer"]["warmup_steps"]),("schedule horizon",r["schedule_horizon_max_steps"],cfg["optimizer"]["schedule_steps"]),
        ("weight decay",r["weight_decay"],cfg["optimizer"]["weight_decay"]),("betas",r["betas"],[cfg["optimizer"]["beta1"],cfg["optimizer"]["beta2"]]),
        ("eps",r["epsilon"],cfg["optimizer"]["eps"]),("grad clip",r["grad_clip"],cfg["optimizer"]["grad_clip"]),
        ("first applied LR",0,0),("log cadence in steps",1,cfg["run"]["log_every"]),("eval cadence",r["validation_every_updates"],cfg["run"]["eval_every"]),
        ("checkpoint cadence",r["checkpoint_every_updates"],cfg["run"]["checkpoint_every"]),("validation sequences",r["validation_sequences"],cfg["evaluation"]["validation_sequences"]),
        ("evaluation microbatch",r["eval_micro_batch_size"],cfg["evaluation"]["micro_batch_size"]),("FFN experts",base["num_experts"],m["a0_moe"]["num_experts"]),
        ("FFN width",base["intermediate_size"],m["intermediate_size"]),("FFN top k",base["num_experts_per_tok"],m["a0_moe"]["top_k"]),
        ("FFN bias update",base["load_bias_update_rate"],m["a0_moe"]["bias_update_rate"]),("shared KV across layers",False,m["shared_kv_pool"]["enabled"])]:
        match(key,a,b)
    for key in ("vocab_size","hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads","head_dim","rms_norm_eps","rope_theta","initializer_range"):
        match(key,base[key],m[key])
    match("rolling checkpoint retention",r["keep_last_n_checkpoints"],3,"用户指定 3–5，选择 3")
    match("gamma",None,m["split_attention"]["gamma_init"],"新增中间层机制")
    match("soft to hard gate, step",None,gate_steps,"新增中间层机制")
    match("earliest eligible extraction",None,190+3*191,"需三个连续稳定窗口")
    match("activation recomputation",False,layers,"仅新架构层重算激活，预检与正式入口一致")
    with (p/"a0_alignment.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(("字段","A0","E05","核对"));writer.writerows(rows)
    assert sum(math.ceil((b-a)/262144) for a,b in zip([0]+r["milestone_tokens"],r["milestone_tokens"])) == r["max_steps"]
    print(path, digest(path), r["max_steps"],r["target_tokens"])

if __name__ == "__main__":
    main()
