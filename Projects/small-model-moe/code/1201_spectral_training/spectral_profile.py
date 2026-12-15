"""Measure the fraction of pretrained per-head Q/K/V weight energy at ranks 1–8."""
import argparse
import csv
import json
from pathlib import Path
import torch
from safetensors import safe_open
from split_model import HEAD, WIDTH, LAYER, MODEL


def run(out):
    out.mkdir(parents=True,exist_ok=True);rows=[]
    torch.set_num_threads(2)
    with safe_open(str(MODEL/'model.safetensors'),framework='pt',device='cpu') as weights:
        for family in 'qkv':
            matrix=weights.get_tensor(f'model.layers.{LAYER}.self_attn.{family}_proj.weight').float().reshape(-1,HEAD,WIDTH)
            for h,w in enumerate(matrix):
                s=torch.linalg.svdvals(w);s2=s.square()
                m=(s>s[0]*torch.finfo(torch.float32).eps*max(w.shape)).sum().item()
                rows.append(dict(family=family,head=h,rank=int(m),original_top1_energy=float(s2[0]/s2.sum()),
                    original_top8_energy=float(s2[:8].sum()/s2.sum()),flattened_top8_energy=min(8,m)/m,
                    frobenius_norm=float(s2.sum().sqrt())))
    with (out/'spectral_initialization.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={}
    for family in 'qkv':
        rr=[r for r in rows if r['family']==family];energy=sum(r['frobenius_norm']**2 for r in rr)
        summary[family]=dict(heads=len(rr),native_top8_energy=sum(r['original_top8_energy']*r['frobenius_norm']**2 for r in rr)/energy,
            native_top1_energy=sum(r['original_top1_energy']*r['frobenius_norm']**2 for r in rr)/energy,
            flat_top8_energy=sum(r['flattened_top8_energy']*r['frobenius_norm']**2 for r in rr)/energy)
    (out/'spectral_initialization.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
