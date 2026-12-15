"""Export all formal matched case scores; optionally replay exact same-dossier wording swaps on CPU."""
import argparse
import itertools
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
import torch

from data_panel import ROOT, ASK,FREQ,OPTIONS,load_text
from micro_model import ARMS,CONTROL_SOURCE,MicroDecoder
from micro_train import loadmatched

RUN=ROOT.parent/'results/micro'
SEEDS=(17,29,43)

def softmax(x):
    x=x-x.max(axis=-1,keepdims=True);y=np.exp(x);return y/y.sum(-1,keepdims=True)

def stock_cases(pairs):
    out=[]
    for arm,seed in itertools.product(ARMS,SEEDS):
        loc=RUN/f'{arm}_{seed}'
        if not (loc/'complete.json').exists():continue
        for dist in (0,128,256):
            for v in ['orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit']:
                with np.load(loc/'predictions'/f'{v}_{dist}.npz') as z:
                    ix=np.array([x[k] for x in pairs for k in ('common_row','rare_row')],int)
                    pred=z['pred'][ix];y=z['gold'][ix];family=z['family'][ix];q=softmax(z['scores_four'][ix].astype(np.float64))
                    for j,row in enumerate(ix):
                        f=int(family[j]);probs={w:float(p) for w,p in zip(OPTIONS[f],q[j])};prob_all=np.exp(z['gold_logprob'][row])
                        out.append(dict(arm=arm,seed=seed,row_id=int(row),id=f'test-{row:05}',family=f,
                                        frequency=int(z['freq'][row]),variant=v,distance=dist,gold=OPTIONS[f][y[j]],
                                        predicted=OPTIONS[f][pred[j]],p_gold_given_four=q[j,y[j]],
                                        p_gold_full=prob_all,route=int(z['route'][row]),all4=json.dumps(probs)))
    return pd.DataFrame(out)

@torch.no_grad()
def same_dossier(pairs,seed,threads):
    from data_generate import Codec
    torch.set_num_threads(threads)
    codec=Codec()
    docs=load_text('test');texts=[];meta=[]
    for pair in pairs:
        d=docs[pair['rare_row']];f=d['family_id']
        for v,sh in itertools.product(('orig','key_edit','irrel_edit'),(0,3)):
            raw=d['versions'][v];before,marker,_=raw['text'].rpartition('\nQuestion: ')
            if not marker:raise ValueError('question separator missing')
            q=ASK[f][sh].format(p=d['person'])
            text=before+marker+q+'\nAnswer:'
            if sh==3:assert text==raw['text']
            texts.append(text);meta.append(dict(row_id=d['row_id'],id=d['id'],family=f,frequency=FREQ[sh],variant=v,question=q,
                                gold=raw['answer'],choices=OPTIONS[f],u=d['u']))
    ids=[codec.ids(t) for t in texts];lens=torch.LongTensor([len(i) for i in ids]);pad=torch.full((len(ids),int(lens.max())),codec.pad)
    for i,z in enumerate(ids):pad[i,:len(z)]=torch.tensor(z)
    fam=torch.tensor([v['family'] for v in meta]);ans=torch.tensor([codec.answer[r['family']] for r in meta])
    donor={};out=[]
    for arm in ARMS:
        path=RUN/f'{arm}_{seed}'
        if not (path/'complete.json').exists():continue
        model=MicroDecoder(arm,seed);model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True));model.eval()
        training=json.loads((path/'complete.json').read_text());steps=training['steps']
        ov=None
        if arm in CONTROL_SOURCE:
            if CONTROL_SOURCE[arm] not in donor:raise ValueError('missing donor')
            q=np.zeros(len(meta),np.int64)
            for shell,variant in itertools.product((1,16),('orig','key_edit','irrel_edit')):
                ix=np.array([i for i,r in enumerate(meta) if r['variant']==variant and r['frequency']==shell])
                q[ix]=loadmatched(donor[CONTROL_SOURCE[arm]][ix],fam[ix].numpy(),seed,'case_dossier')
            ov=torch.from_numpy(q)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            if arm=='G5cluster':
                enc=MicroDecoder(arm,seed);enc.load_state_dict(torch.load(path/'cluster_encoder.pt',map_location='cpu',weights_only=True));enc.eval()
                state=enc.prefix(pad,lens)[1].float()
                ov=(torch.nn.functional.normalize(state-model.cluster_mean,dim=-1)@model.centers.T).argmax(-1)
                del enc
            z,route,*_=model(pad,lens,fam,steps,steps,override=ov)
        logits=model.project(z);four=logits.gather(1,ans).double().softmax(-1).numpy();route=route.numpy();donor[arm]=route
        if arm in ['G1','G2']:route[:]=-1
        for rec,pr,l in zip(meta,four,route):
            f=rec['family'];p={w:float(val) for w,val in zip(rec['choices'],pr)}
            out.append(dict(arm=arm,seed=seed,**{k:v for k,v in rec.items() if k!='choices'},route=int(l),
                            pred=OPTIONS[f][pr.argmax()],p_gold_given_four=p[rec['gold']],all4=json.dumps(p)))
        del model
    return pd.DataFrame(out)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--same-dossier',action='store_true');parser.add_argument('--seed',type=int,default=17);parser.add_argument('--threads',type=int,default=4);a=parser.parse_args()
    pairs=json.loads((ROOT/'case_pairs.json').read_text())['pairs'];out=RUN/'analysis';out.mkdir(exist_ok=True,parents=True)
    t=stock_cases(pairs);t.to_csv(out/'case_pairs_all_predictions.csv',index=False)
    if a.same_dossier:
        d=same_dossier(pairs,a.seed,a.threads);d.to_csv(out/f'same_dossier_wording_{a.seed}.csv',index=False)
    print('formal case/model/view rows',len(t),flush=True)

if __name__=='__main__':main()
