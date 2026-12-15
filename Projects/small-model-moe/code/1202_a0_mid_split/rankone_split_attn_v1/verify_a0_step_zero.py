"""Compare real held-out logits on the same GPU and frozen native initial state."""
from pathlib import Path
import copy,json
import numpy as np
import torch
from torch.nn import functional as F
from a0_formal import SplitA0,import_native,write

here=Path(__file__).resolve().parent
cfg=json.loads((here/'configs/a0_8l_mid_split_hier_qo_submit.json').read_text())
ref=cfg['a0_reference']
native,*_=import_native(cfg)
from evaluation import EvalData
from routing import score,set_scores
torch.manual_seed(17);torch.backends.cuda.matmul.allow_tf32=False
base=native(ref['native_contract']['model'])
ck=torch.load(ref['initial_identity']['path'],map_location='cpu',mmap=True)
base.load_state_dict(ck['model'],strict=True);del ck
model=SplitA0(copy.deepcopy(base),cfg).cuda().eval();base=base.cuda().eval()
cache=EvalData('cuda')
seq_indices=[0,1]
x=torch.stack([torch.from_numpy(np.array(cache.tokens[i*2048:(i+1)*2048])) for i in seq_indices]).cuda().long()
y=torch.stack([torch.from_numpy(np.array(cache.tokens[i*2048+1:(i+1)*2048+1])) for i in seq_indices]).cuda().long()
ci=torch.cat([cache.i[i*2048:(i+1)*2048] for i in seq_indices]).long().cuda()
cv=torch.cat([cache.v[i*2048:(i+1)*2048] for i in seq_indices]).float().cuda()
scores,_=score(ci,cv,cache.frozen)
set_scores(model,scores);set_scores(base,scores)
with torch.inference_mode(),torch.autocast('cuda',torch.bfloat16):
    _,h0=base.forward_features(x)
    _,h1=model.forward_features(x)
    max_abs=0.;totals=[0.,0.]
    for a,b,t in zip(h0.reshape(-1,1024).split(128),h1.reshape(-1,1024).split(128),y.flatten().split(128)):
        la=F.linear(a,base.output_weight).float();lb=F.linear(b,model.output_weight).float()
        max_abs=max(max_abs,float((la-lb).abs().max()))
        totals[0]+=float(F.cross_entropy(la,t,reduction='sum'));totals[1]+=float(F.cross_entropy(lb,t,reduction='sum'))
    exact_routes=[torch.equal(a.moe.last_selected,b.moe.last_selected) for a,b in zip(base.blocks,model.blocks)]
    d=dict(direct_hidden_max_abs=float((h0-h1).abs().max()),vocab_logits_max_abs=max_abs,
           native_nll=totals[0]/y.numel(),split_nll=totals[1]/y.numel(),same_ffn_routes=exact_routes,
           real_eval_sequences=seq_indices,valid_targets=y.numel(),full_vocabulary=base.config.vocab_size,
           tested_logits=y.numel()*base.config.vocab_size,gamma=cfg['model']['split_attention']['gamma_init'],
           qkv_rank_zero=True,precision='BF16 forward and vocabulary GEMM; FP32 CE',initial_sha=ref['initial_identity']['sha256'])
    write(here/'audit/native_vs_split_step_zero.json',d)
    print(json.dumps(d))
