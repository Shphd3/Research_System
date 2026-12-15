"""Run the supplied split attention on one real, frozen Qwen layer and one held-out prompt."""
import json
import math
import sys
from pathlib import Path

import torch

RUN = Path("/data/250010109/MoE_Router/experiments/1202_qo_training/attachment_audit")
E03 = RUN.parents[1] / "1202_entity_routing/data"
OFFICIAL = Path("/data/250010109/model_cache/Qwen3-0.6B-Base-official")
sys.path.insert(0, str(RUN / "src/rankone_split_attn_v1"))
sys.path.append("/data/250010109/dependency_packages/hf_transformers_qwen3")
from model import DecoderLayer, Qwen3Config, _rope
from rankone import RankOneLinear
from safetensors import safe_open
from tokenizers import Tokenizer


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    tokenizer = Tokenizer.from_file(str(OFFICIAL / "tokenizer.json"))
    with (E03 / "test.jsonl").open() as f:
        item = next(json.loads(line) for line in f if '"test-00706"' in line)
    ids = tokenizer.encode(item["prompt"], add_special_tokens=False).ids
    cfg = Qwen3Config()
    cos, sin = _rope(len(ids), cfg.head_dim, cfg.rope_theta, "cpu", torch.float32)
    with safe_open(str(OFFICIAL / "model.safetensors"), framework="pt", device="cpu") as weights:
        x = weights.get_tensor("model.embed_tokens.weight")[ids][None].float()
        for i in range(14):
            with torch.device("meta"):
                layer = DecoderLayer(cfg)
            prefix = f"model.layers.{i}."
            state = {key[len(prefix):]: weights.get_tensor(key).float() for key in weights.keys() if key.startswith(prefix)}
            layer.load_state_dict(state, strict=True, assign=True)
            if i < 13:
                x = layer(x, cos, sin)
    x = layer.input_layernorm(x)
    a = layer.self_attn
    original = a(x, cos, sin)
    cfg.split_attention = {"enabled":True,"fusion":"smooth_gate","gamma_init":0.,"alpha_res":1.}
    a.configure(13,None,{13},set())
    reconstruction = {}
    for letter in ("q", "k", "v", "o"):
        name = letter+"_proj"
        dense = getattr(a,name)
        mod = RankOneLinear(dense.weight, expert_scale_mode="fixed_at_extraction")
        mod.expert_mutual_orthogonality=False
        u,s,vh=torch.linalg.svd(dense.weight,full_matrices=False)
        mod.append(u[:,0],vh[0],s[0])
        setattr(a,name,mod)
        inp=x if letter!="o" else torch.linspace(-1,1,dense.weight.shape[1])[None,None,:]
        common,residual=mod.forward_split(inp)
        reconstruction[letter]=float((common+residual-dense(inp)).abs().max())
    records = {}
    native_attend=a.attend
    def trace(q,kv,cos,sin,monitor,branch):
        queries=a.positioned(q,a.q_norm,cfg.num_attention_heads,cos,sin)
        keys=kv[0]
        scores=(queries[0,0,-1] @ keys[0,0].T)/math.sqrt(cfg.head_dim)
        mass=scores.softmax(-1)
        top=mass.topk(4)
        records[branch]=dict(top_tokens=[dict(position=i,token=tokenizer.decode([ids[i]]),mass=float(w)) for i,w in zip(top.indices.tolist(),top.values.tolist())],
                             first_token=float(mass[0]),evidence=[dict(position=i,token=tokenizer.decode([ids[i]]),mass=float(mass[i])) for i in item["evidence_pos"]])
        return native_attend(q,kv,cos,sin,monitor,branch)
    a.attend=trace
    takeover=a(x,cos,sin)
    a.gamma.fill_(1.)
    split=a(x,cos,sin)
    assert set(records)=={"original","residual","common"}
    close=float((original-takeover).abs().max())
    rel=float((original[:,-1]-split[:,-1]).norm()/original[:,-1].norm())
    assert torch.isfinite(split).all() and close<1e-4 and rel>1e-4
    result=dict(item=item["id"],question=item["question"],answer=item["answer"],middle=item["u"],length=len(ids),
                actual_checkpoint="official Qwen3-0.6B-Base, FP32 CPU replay through L13",layer=13,head=0,
                operation="manual leading singular triplet per Q/K/V/O; no expert updates, single attention layer, no language head",
                gamma0_vs_original_max_abs=close,gamma1_vs_original_last_token_relative_l2=rel,
                component_reconstruction_max_abs=reconstruction, attention_at_last_position=records)
    (RUN/"real_qwen_layer13.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result,ensure_ascii=False))

if __name__=="__main__":
    main()
