"""Deploy a frozen SAE router on standalone, unlabelled lookup-prefix strings and verify cached routes."""
import argparse
import json
import os
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION','python')
import torch
import numpy as np
from torch.nn import functional as F
from tokenizers import Tokenizer
from c_common import ROOT, SEEDS, TOKENIZER, EndpointBase, folder, json_rows, text_row, tokenize, atomic, cross_template
from c_prepare import warmup
from reasoning_clusters import Dictionary


class FrozenRouter:
    def __init__(self,panel,seed):
        from c_experts import locked_method
        method,_=locked_method(panel)
        self.method=method
        path=folder(panel,seed)
        if panel=='full':
            from c_full import FullBase
            gate=json.loads((ROOT/'A/gate.json').read_text())
            if not gate['passed']:raise RuntimeError('full retrieval requires passed gate')
            self.model=FullBase(gate,seed)
        else:self.model=EndpointBase(seed)
        if not (path/'warm.pt').is_file():raise FileNotFoundError(path/'warm.pt')
        warmup(self.model,panel,seed,path)
        data=torch.load(path/'sae.pt',map_location='cuda',weights_only=True)
        self.means=data['template_means']
        self.d=Dictionary(1024).cuda().requires_grad_(False)
        self.d.load_state_dict(data['state'])
        cfg=torch.load(path/'routers.pt',map_location='cuda',weights_only=True)
        self.masks=cfg['masks'];self.centers=cfg['centers']
        self.tok=Tokenizer.from_file(str(TOKENIZER))

    @torch.inference_mode()
    def both(self,prompts):
        templates=['paraphrase' if t.startswith('State tables:\n') else 'base' for t in prompts]
        ids,lens=tokenize(self.tok,prompts)
        h,_,_=self.model.features(ids,lens)
        x=h-torch.stack([self.means[k] for k in templates])
        z=self.d.code(x)
        return {m:(F.normalize(z*mask)@self.centers[m].T).argmax(1).cpu().numpy() for m,mask in self.masks.items()}

    def __call__(self,prompts):
        return self.both(prompts)[self.method]


def third_template(row):
    lines=row['prompt'].splitlines()
    start,a,b,_=lines[-1].split()
    # Unseen word order and query syntax. The render preserves all four tables, the start, and both lookup keys.
    return "The four maps are listed below.\n"+'\n'.join(lines[:4])+f"\nStarting at {start}, apply {a}. Next apply {b}. Which code follows?"


def check(panel,seed):
    router=FrozenRouter(panel,seed)
    path=folder(panel,seed);rows=json_rows('test')
    result={}
    with np.load(path/'routes.npz') as assignments:
        for mode in ('base','paraphrase'):
            text=[text_row(r,mode) for r in rows];pred=[]
            for i in range(0,len(text),64):pred.extend(router(text[i:i+64]))
            name='test_'+router.method+('_paraphrase' if mode=='paraphrase' else '')
            target=assignments[name];mismatch=np.flatnonzero(np.asarray(pred)!=target)
            result[mode]=dict(n=len(pred),disagreements=mismatch.tolist())
    if any(v['disagreements'] for v in result.values()):raise RuntimeError(str(result))
    fresh=[third_template(r) for r in rows];pred={'c1':[],'c2':[]}
    for off in range(0,len(fresh),64):
        for m,v in router.both(fresh[off:off+64]).items():pred[m].extend(v)
    metrics={};arr={}
    with np.load(path/'routes.npz') as cached:
        for m in pred:
            r=np.array(pred[m]);stat,delta=cross_template(rows,cached['test_'+m],r)
            metrics[m]={**stat,'loads':np.bincount(r,minlength=4).tolist()}
            arr[m]=r;arr[m+'_delta']=delta
    atomic(path/'novel_template.json',metrics);np.savez_compressed(path/'novel_template.npz',**arr)
    
    atomic(path/'online_parity.json',dict(seed=seed,panel=panel,selected=router.method,checks=result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--panel',choices=['endpoint','full'],required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
    check(a.panel,a.seed)
