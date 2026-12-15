"""Hold the BF16 hidden and original forward batch fixed, vary only FP32 output projection."""
import argparse
import csv
import numpy as np
import torch
from torch.nn import functional as F
from a_data import OUT, Dataset, ANSWERS,DIGITS
from a_model import LookupModel
from a_stage2 import ARMS,gate_status,stage2_ids,answer_prompt,AnswerIntervention,answer_hidden
from a_curriculum import prepare_runtime


@torch.inference_mode()
def run(seed):
    prepare_runtime();gate=gate_status();mode=gate['mode']
    model=LookupModel.from_checkpoint(gate['checkpoints'][str(seed)])
    out=OUT/'same_hidden_vocab'/str(seed);out.mkdir(parents=True,exist_ok=True)
    summary=[]
    for arm in ['A1',*ARMS]:
        if arm!='A1':
            folder=OUT/'A2_suffix'/f'{arm}_{seed}'
            state=torch.load(folder/'resume.pt',weights_only=False,map_location='cuda')
            assert state['step']==500
            inter=AnswerIntervention(model,arm,seed);inter.load_state_dict(state['weights']);del state
        for dist in (0,128,256):
            for variant in ('','ctrl','flip'):
                if arm=='A1' and (dist or variant):continue
                table=Dataset('test',variant,dist);key=f'd{dist}_{variant or "orig"}'
                bs=128 if not dist else 32
                count=len(table) if not dist and not variant else 128
                idx=np.arange(count)
                if arm=='A1':
                    records=dict(np.load(OUT/f'{mode}_{seed}'/'test_predictions.npz'))
                    archived=records['z_scores'];gold=DIGITS[table.d['end']];choices=DIGITS
                else:
                    records=dict(np.load(folder/(key+'.npz')))
                    archived=records['logits'];gold=records['labels'];choices=ANSWERS
                saved4=[];savedv=[];topv=[]
                for start in range(0,count,bs):
                    sub=idx[start:start+bs];row=table.take(sub)
                    if arm=='A1':
                        ids,pos=stage2_ids(model,row,mode,'cuda',False)
                        h=model.forward_features(ids,pos)[0]
                    else:
                        ids,pos,_=answer_prompt(model,row,mode,'cuda')
                        h=answer_hidden(model,inter,ids,pos,row,'cuda')
                    h=h[:,0].float()
                    four=F.linear(h,model.fp32_head[choices])
                    dense=F.linear(h,model.fp32_head)
                    saved4.append(four.cpu().numpy());savedv.append(dense[:,choices].cpu().numpy())
                    topv.append(dense.argmax(1).cpu().numpy())
                four,dense,top=map(np.concatenate,(saved4,savedv,topv))
                sf=choices[four.argmax(1)];sd=choices[dense.argmax(1)];old=choices[archived[idx].argmax(1)]
                summary.append(dict(arm=arm,seed=seed,panel=key,n=count,batch=bs,
                              same_hidden_four_vs_dense_different=int(np.sum(sf!=sd)),
                              same_hidden_four_vs_dense_max_abs=float(np.abs(four-dense).max()),
                              original_batch_four_vs_archived_different=int(np.sum(sf!=old)),
                              original_batch_four_vs_archived_max_abs=float(np.abs(four-archived[idx]).max()),
                              full_vocab_correct=int(np.sum(top==gold[idx])),
                              four_candidate_correct=int(np.sum(sd==gold[idx]))))
                np.savez_compressed(out/f'{arm}_{key}.npz',base_id=idx,gold=gold[idx],selected_four=four,
                                    dense_four=dense,archived_four=archived[idx],top_full=top)
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);run(p.parse_args().seed)
