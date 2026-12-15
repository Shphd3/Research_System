"""Unadapted Qwen predictions on the eight prespecified matched examples."""
import csv
import json
import torch
from torch.nn import functional as F
from qwen_train import DATA,OUT,LookupModel,candidate_ids,load_panel
from data_panel import OPTIONS


@torch.inference_mode()
def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    model=LookupModel(17,device='cpu').requires_grad_(False)
    pairs=json.loads((DATA/'case_pairs.json').read_text())['pairs']
    indices=[p[l+'_row'] for p in pairs for l in ('common','rare')]
    for v in ('orig','key_edit','irrel_edit'):
        panel=load_panel('test',v);lengths=torch.as_tensor(panel['lengths'][indices].astype('int64'))
        inp=torch.as_tensor(panel['input_ids'][indices,:int(lengths.max())].astype('int64'))
        pos=lengths[:,None]-1;h=model.forward_features(inp,pos)[0][:,0]
        scores=F.linear(h.float(),model.fp32_head);c=candidate_ids(panel)
        for j,i in enumerate(indices):
            family=int(panel['family_id'][i]);gold=int(panel['labels'][i]);four=scores[j,torch.as_tensor(c[family*4:family*4+4])]
            all16=scores[j,torch.as_tensor(c)];words=OPTIONS[family];guess=int(four.argmax());g16=int(all16.argmax())
            rows.append(dict(row_id=i,case=f'test-{i:05}',family=family,frequency=int(panel['frequency'][i]),variant=v,gold=words[gold],
                             pred4=words[guess],p4_gold=float(four.softmax(0)[gold]),pred16=OPTIONS[g16//4][g16%4],
                             p16_gold=float(all16.softmax(0)[4*family+gold]),p_vocab_gold=float(scores[j].softmax(0)[c[4*family+gold]]),
                             pred_vocab_id=int(scores[j].argmax())))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'frozen_eight_cases_cpu.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print('untuned Qwen original correct',sum(r['gold']==r['pred4'] for r in rows if r['variant']=='orig'),'/ 8')


if __name__=='__main__':main()
