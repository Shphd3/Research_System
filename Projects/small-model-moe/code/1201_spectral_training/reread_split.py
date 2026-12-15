"""Keep the BF16 trained network and recompute only the tied output projection in FP32."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from split_model import SplitModel,rms
from train_split import Panel,ROOT,digest,dump,evaluate


class Readout:
    def __init__(self,model):
        self.model=model
        self.weight32=model.embed.weight.float()
        # Capture the native last block's residual so both projections share every earlier computation.
        last=model.layers[-1]
        finish=last.finish
        def save_final(x,write):
            self.residual=finish(x,write)
            return self.residual
        last.finish=save_final
        self.native_choices=[]
    def logits(self,ids,lengths):
        native=self.model.logits(ids,lengths)
        self.native_choices.append(native[:,self.choices].cpu().numpy())
        normed=rms(self.model.attn.select(self.residual,lengths),self.model.norm)
        self.residual=None
        return F.linear(normed.float(),self.weight32)


def run(root,arm,seed,batch,edits):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run=root/'split'/f'{arm}_s{seed}';out=root/'split_analysis'/'fp32_readout'/f'{arm}_s{seed}'
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((run/'config.json').read_text());last=json.loads((run/'result.json').read_text())['step']
    ckpt=run/f'ckpt_{last:06d}.pt'
    model=SplitModel(arm,seed,torch.bfloat16,'cuda');state=torch.load(ckpt,map_location='cpu',weights_only=True)
    model.load_adapter(state['adapters'])
    reader=Readout(model);results={};eq={}
    for name in ['test']+(['test_flip','test_ctrl','test_long'] if edits else []):
        panel=Panel(root/'data'/(name+'.npz'));reader.choices=torch.tensor(panel.choices,device='cuda')
        reader.native_choices=[]
        results[name]=evaluate(reader,panel,'cuda',batch,cfg['eval_limit'],store=out/(name+'_predictions.npz'))
        current=np.concatenate(reader.native_choices)
        with np.load(run/(name+'_predictions.npz')) as saved:
            ref=saved['candidate_logits']
        diff=current-ref
        eq[name]=dict(native_bf16_candidate_equal_fraction=float((diff==0).mean()),
                      native_bf16_candidate_max_abs=float(np.max(np.abs(diff))),
                      native_bf16_argmax_equal_fraction=float((current.argmax(1)==ref.argmax(1)).mean()))
        np.savez_compressed(out/(name+'_native_candidates.npz'),candidate_logits=current)
    dump(out/'result.json',dict(arm=arm,seed=seed,step=last,checkpoint_sha256=digest(ckpt),
        device=torch.cuda.get_device_name(),torch=torch.__version__,batch=batch,
        projection='FP32 inputs and tied weights, TF32 disabled; model through final normalization in native BF16',
        match_native=eq,metrics=results))
    print(json.dumps(dict(arm=arm,seed=seed,orig_native=eq['test'],fp32=results['test']['overall'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arm',choices=list('ABCD'),required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--batch',type=int,default=64);p.add_argument('--edits',action='store_true')
    a=p.parse_args();run(a.root,a.arm,a.seed,a.batch,a.edits)
