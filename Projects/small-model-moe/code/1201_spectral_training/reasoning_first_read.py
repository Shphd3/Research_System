"""Compare actual first-position mass and value write in the two branches at the decision."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from reasoning_probes import OUT, ROOT, TOKENIZER, Tokenizer, batch, start_model, save_table

def panels():
    weather=[r for r in map(json.loads,(OUT/'C0/input_tokens.jsonl').open()) if r['id'].startswith('weather-') and r['variant']=='original' and r['probe']=='decision']
    w=[(r['id'],r['ids'],[r['token_spans'][f'weather{r["travel_city"]}'][0]]) for r in weather]
    dat=np.load(ROOT/'test.npz');sub=[]
    for c in range(16):
        idx=np.flatnonzero(dat['combo']==c)[:32];sub.extend(idx)
    t=[(f'test-{j:05}',dat['input_ids'][j].tolist(),dat['evidence_pos'][j].tolist()) for j in sub]
    return {'weather':w,'lookup':t}

@torch.inference_mode()
def build(args):
    m=start_model(args.arm,args.checkpoint);tok=Tokenizer.from_file(str(TOKENIZER));out=OUT/args.tag;out.mkdir(parents=True,exist_ok=True)
    raw=[];report=[]
    for pname,records in panels().items():
        for i in range(0,len(records),32):
            rows=records[i:i+32];ids,n=batch([r[1] for r in rows],m.device)
            feat=m.inspect(ids,n,(n-1)[:,None])
            for j,(item,_,evidence) in enumerate(rows):
                first=int(ids[j,0])
                for br,branch in feat.items():
                    al=branch['probs'][j,0];v=branch['v'][j].repeat_interleave(2,1).float()
                    def contribution(pos):
                        y=torch.einsum('ht,thd->hd',al[:,pos],v[pos]).flatten()
                        return float(F.linear(y,m.attn.base.o_proj.weight.float()).norm())
                    raw.append(dict(panel=pname,id=item,branch=br,first_token=tok.decode([first]),first_id=first,first_mass=float(al[:,0].mean()),evidence_mass=float(al[:,evidence].sum(1).mean()),first_write_l2=contribution([0]),evidence_write_l2=contribution(evidence),length=int(n[j]),n_evidence=len(evidence)))
        rows=[r for r in raw if r['panel']==pname]
        for br in (['tail'] if args.arm=='A' else ['head','tail']):
            sel=[r for r in rows if r['branch']==br]
            report.append(dict(panel=pname,branch=br,n=len(sel),**{k:np.mean([r[k] for r in sel]) for k in ['first_mass','evidence_mass','first_write_l2','evidence_write_l2']}))
    save_table(out/'first_position_read.csv',raw);save_table(out/'first_position_summary.csv',report)
    print(report)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--tag',required=True);a.add_argument('--arm',default='C');a.add_argument('--checkpoint');torch.set_num_threads(4);build(a.parse_args())
