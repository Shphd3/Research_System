"""Paired Wikipedia next-token losses at initialization and after synthetic training."""
import argparse
import csv
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
from split_model import SplitModel, LAYER, rms
ROOT=Path('/data/250010109/MoE_Router/experiments/1201_spectral_training')
SOURCE=Path('/data/250010109/datasets/m2d2_wikipedia_3x3/processed/m2d2_3x3_seq256.pt')
SHA='8cd04d99ad2576d8a149dc145c83b29d5a977178419304c4490cf8e10cba51a8'

@torch.inference_mode()
def losses(model, ids):
    lens=torch.full((len(ids),),ids.shape[1],dtype=torch.long,device=ids.device)
    x=model.embed(ids)
    rope=model.rope(ids)
    for i,layer in enumerate(model.layers):
        normed=rms(x,layer.pre)
        write=model.attn(normed,rope,lens) if i==LAYER else layer.attn(normed,rope)
        x=layer.finish(x,write)
    vec=rms(x[:,63:-1],model.norm)
    target=ids[:,64:]
    parts=[]
    for chunk in range(0,192,24):
        logits=F.linear(vec[:,chunk:chunk+24],model.embed.weight).float()
        parts.append(F.cross_entropy(logits.transpose(1,2),target[:,chunk:chunk+24],reduction='none'))
    return torch.cat(parts,dim=1).mean(1).tolist()

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--arm',required=True)
    a.add_argument('--seed',type=int,required=True)
    args=a.parse_args()
    digest=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest!=SHA:raise ValueError('Source hash differs from registered asset')
    data=torch.load(SOURCE,map_location='cpu',weights_only=False)['splits']['confirmation']
    _,domains=np.unique(np.column_stack([np.asarray(data['coarse']),np.asarray(data['fine'])]),axis=0,return_inverse=True)
    if len(np.unique(domains))!=9:raise ValueError('Expected nine coarse/fine pairs')
    rng=np.random.default_rng(1201)
    idx=np.concatenate([rng.choice(np.flatnonzero(domains==d),8,replace=False) for d in np.unique(domains)])
    ids=data['input_ids'][idx].long().cuda()
    model=SplitModel(args.arm,args.seed,torch.bfloat16,'cuda').eval()
    path=ROOT/'split'/f'{args.arm}_s{args.seed}'
    rows=[]
    for step in (0,500):
        cp=path/f'ckpt_{step:06}.pt'
        model.load_adapter(torch.load(cp,map_location='cpu',weights_only=False)['adapters'])
        nll=[]
        for start in range(0,len(ids),4):
            nll.extend(losses(model,ids[start:start+4]))
        for i,v in zip(idx,nll):rows.append([step,int(i),int(domains[i]),data['row_id'][i],192,v])
    with (path/'wikipedia_nll_9domains.csv').open('w') as f:
        out=csv.writer(f);out.writerow(['step','index','domain','source_id','target_tokens','mean_nll']);out.writerows(rows)
    print(json.dumps({step:float(np.mean([k[-1] for k in rows if k[0]==step])) for step in (0,500)}))

if __name__=='__main__':main()
