"""Count distinct source, resident, and active scalars on the native and split execution paths."""
import math
import json
from safetensors import safe_open
from split_model import MODEL,HEAD,H,KV,WIDTH
from train_split import ROOT,dump

with safe_open(str(MODEL/'model.safetensors'),framework='pt') as weights:
    shapes={k:weights.get_slice(k).get_shape() for k in weights.keys()}
assert 'lm_head.weight' not in shapes
source=sum(math.prod(s) for s in shapes.values())
embedding=math.prod(shapes['model.embed_tokens.weight'])
qkv=(H+2*KV)*HEAD*WIDTH
adapter=(H+2*KV)*4*(WIDTH+HEAD)
rows={}
for arm in 'ABCD':
    branch_extra=0 if arm=='A' else 2*qkv
    inactive=0 if arm=='A' else qkv
    resident=source+branch_extra+adapter;active=resident-inactive
    rows[arm]=dict(source_checkpoint_scalars=source,tied_embedding_and_readout=embedding,
        derived_split_scalars_stored=branch_extra,original_qkv_stored_but_unused=inactive,
        resident_model_scalars=resident,trainable_scalars=adapter,
        active_at_last_position_including_full_vocab_readout=active,
        active_for_other_prefix_positions_body_plus_one_embedding_row=active-embedding+WIDTH,
        frozen_BF16_plus_FP32_adapter_bytes=(resident-adapter)*2+adapter*4)
out=ROOT/'split_analysis'
dump(out/'parameter_inventory.json',dict(arms=rows,definition='Counts each tied/source/derived weight scalar once, excludes computed RoPE values, optimizer state, gradients and temporary activations. L13 full-width W_H,W_T are stored as frozen buffers. A supervised final query reads the full tied vocabulary matrix. Other individual prefix positions look up one row.'))
print(json.dumps(rows))
