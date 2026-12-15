"""Generate the treatment recipe directly from the current 50B A0 receipt."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/250010109/MoE_Router/experiments")
BASELINE = ROOT / "20261031_dense_order_aligned_moe_baseline"
EVAL = ROOT / "20261109_teacher_routing_signal_concentration"
RUN = ROOT / "1205_rankone_detail_qk"
reference = BASELINE / "runs/formal/resolved_config.json"
receipt = json.loads(reference.read_text())
base = receipt["config"]
cfg = json.loads((HERE.parent / "1204_independent_qk/config.json").read_text())
cfg.pop("independent_qk")
cfg["a0_reference"].update(
    source_dir=str(BASELINE), resolved_config=str(reference),
    resolved_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
    native_contract=base, initial_identity=receipt["initial_identity"],
)
cfg["run"].update(setting="rankone_detail_qk_s17", out_dir=str(RUN / "formal"),
                  log_every=10, seed=base["seed"],
                  eval_every=base["validation_every_updates"],
                  checkpoint_every=base["checkpoint_every_updates"],
                  keep_last_checkpoints=base["keep_last_n_checkpoints"])
cfg["training"].update(max_steps=base["max_steps"], micro_batch_size=base["micro_batch_size"],
                       grad_accum_steps=base["gradient_accumulation_steps"], recompute_split_layers=[2, 3, 4, 5])
cfg["optimizer"].update(lr=base["learning_rate"], warmup_steps=base["warmup_steps"],
                        schedule_steps=base["schedule_horizon_max_steps"],
                        weight_decay=base["weight_decay"], beta1=base["betas"][0], beta2=base["betas"][1],
                        eps=base["epsilon"], grad_clip=base["grad_clip"],
                        post_extraction_residual_lr_multiplier=2.0)
cfg["rankone"].update(target_layers=[2, 3, 4, 5],
                      target_suffixes=["self_attn.q_proj", "self_attn.k_proj"] +
                      [f"self_attn.q_side.experts.{i}" for i in range(4)])
cfg["detail_qk"] = dict(target_layers=[2, 3, 4, 5], groups=4, expansion=2, top_features=32, gamma_init=0.1,
                       reconstruction_weight=0.01, balance_weight=0.01, min_leaf_tokens_per_window=8192)
cfg["evaluation"].update(source_dir=str(EVAL), native_small_validation_sequences=base["validation_sequences"],
                         paired_a0_eval=str(EVAL / "runs/A0/validation.jsonl"))
cfg["distributed"]["world_size"] = base["world_size"]
(HERE / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
