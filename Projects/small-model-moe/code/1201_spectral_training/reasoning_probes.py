"""Text, causal attention reads, and source-specific writes at an answer-free decision."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from split_model import SplitModel
from data_panel import ROOT, TOKENIZER

BOB_FILE = ROOT.parents[1]/'1130_long_range_reasoning/round3_nonlexical_mlp_trace/proof_panel.jsonl'
BOB_ID = 'AttNeg-OWA-D5-32/Q11:A:0'
OUT = ROOT.parent/'reasoning'
VERSIONS = ['original','weather','irrelevant','destination']

def weather_cases():
    # Every destination's route, initial weather, and answer-code orientation crossed.
    # The role/field order alternates, so within paired layouts evidence comes before and after bag.
    for i in range(32):
        cities = ('East','West') if i%2==0 else ('North','South')
        destination, outdoor, rainy, codeswap = [(i//n)%2 for n in (2,4,8,16)]
        for v in VERSIONS:
            trip = destination ^ (v=='destination')
            rain_city = rainy ^ (v=='weather')
            bag = 'blue' if v=='irrelevant' else 'gray'
            rule = 'Rule: collect an umbrella exactly when it rains at the destination and the route there is open. Otherwise leave it.'
            codes = ['L','M'] if not codeswap else ['M','L']
            full = rule + f' Code for collect: {codes[0]}. Code for leave: {codes[1]}.\n'
            spans = {}
            def add(key,s):
                nonlocal full
                p=len(full);full+=s;spans[key]=(p,len(full))
            for j in ([0,1] if i%2==0 else [1,0]):
                full += cities[j]+' route:'
                add('route'+str(j),' open' if j==outdoor else ' covered')
                full+='. '
            full+='\nDistrict records ('
            weather_first=(i%2==0)
            full+=('weather, bag color' if weather_first else 'bag color, weather')+'):\n'
            for j in ([0,1] if (i//2)%2==0 else [1,0]):
                full+=cities[j]+':'
                w=' rain' if j==rain_city else ' sun'
                if weather_first: add('weather'+str(j),w);full+=',';add('bag'+str(j),' '+bag)
                else: add('bag'+str(j),' '+bag);full+=',';add('weather'+str(j),w)
                full+='.\n'
            full+='Lin travels to';add('trip',' '+cities[trip]);full+='.'
            collect=trip==rain_city and trip==outdoor
            qtrip="\nDestination district? Answer:"
            qweather="\nWeather at the destination? Answer:"
            qdecision="\nWhich action code applies? Answer:"
            step1='\nDestination: '+cities[trip]+'.'
            step2='\nDestination weather: '+('rain' if trip==rain_city else 'sun')+'.'
            steps=[
                ('destination',qtrip,cities,trip,[]),
                ('weather',qweather,['rain','sun'],int(trip!=rain_city),[]),
                ('decision',qdecision,codes,int(not collect),[]),
                ('guided_weather',step1+qweather,['rain','sun'],int(trip!=rain_city),[step1]),
                ('guided_decision',step1+step2+qdecision,codes,int(not collect),[step1,step2]),
            ]
            for step,query,choices,answer,trace in steps:
                marked={k:val for k,val in spans.items()}
                cursor=len(full)
                for z,s in enumerate(trace):
                    marked['given_step'+str(z+1)]=(cursor,cursor+len(s));cursor+=len(s)
                yield dict(id=f'weather-{i:02}',variant=v,probe=step,text=full+query,spans=marked,labels=[' '+c for c in choices],gold=answer,travel_city=trip,rain_city=rain_city,matched_edit_gap=2)

def bob_cases():
    source=next(r for r in map(json.loads,BOB_FILE.open()) if r['id']==BOB_ID)
    clauses=['If someone is kind then they are blue.','Kind, blue people are smart.','If someone is smart then they are cold.','All cold people are red.','If someone is red then they are quiet.']
    for ver,key in zip(['original','weather','irrelevant'],['orig','flip_premise','irrelevant_ctrl']):
        s=source[key];marked={}
        relevant='silver' if ver=='weather' else 'kind';control='mild' if ver=='irrelevant' else 'calm'
        for col,token in [('relevant',relevant),('control',control)]+[(f'rule{i+1}',r) for i,r in enumerate(clauses)]:
            start=s.index(token);marked[col]=(start,start+len(token))
        yield dict(id=BOB_ID,variant=ver,probe='decision',text=s,spans=marked,labels=source['options'],gold=source['gold']^(ver=='weather'),matched_edit_gap=2)
        intro=s.split('\n\n')[0]
        # Add only logically established steps. In the counterfactual no positive chain is licensed.
        for i,pred in enumerate(['blue','smart','cold','red','quiet']):
            prefix=intro
            if ver!='weather' and i:
                known=' '.join('Bob is '+s+'.' for s in ['blue','smart','cold','red'][:i]);prefix+='\nDerived: '+known
            text=prefix+f'\nCan "Bob is {pred}" be derived? Answer yes or no. Answer:'
            yield dict(id=BOB_ID,variant=ver,probe='step_'+pred,text=text,spans=marked,labels=source['options'],gold=int(ver=='weather'),matched_edit_gap=2)

def tokenize(row,tok):
    enc=tok.encode(row['text'],add_special_tokens=False)
    row['ids']=enc.ids;row['query_idx']=len(enc.ids)-1
    row['answer_ids']=[]
    for label in row['labels']:
        extended=tok.encode(row['text']+label,add_special_tokens=False)
        assert extended.ids[:-1]==enc.ids,(label,row['text'])
        row['answer_ids'].append(extended.ids[-1])
    row['token_spans']={}
    for name,(c,d) in row['spans'].items():
        assert 0<=c<d<=len(row['text'])
        tokens=[i for i,(a,b) in enumerate(enc.offsets) if a<d and b>c]
        assert tokens
        row['token_spans'][name]=[min(tokens),max(tokens)+1]
    return row

def save_table(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def batch(seqs,device):
    length=torch.tensor([len(s) for s in seqs],device=device)
    ids=torch.zeros((len(seqs),int(length.max())),dtype=torch.long,device=device)
    for j,s in enumerate(seqs):ids[j,:len(s)]=torch.as_tensor(s,device=device)
    return ids,length

def start_model(arm,checkpoint,dtype=torch.bfloat16):
    model=SplitModel(arm=arm,dtype=dtype)
    if checkpoint:
        state=torch.load(checkpoint,map_location='cpu')
        model.load_adapter(state['adapters'])
    return model

@torch.inference_mode()
def measure(model,rows,out):
    reads=[];stats=[];captures={}; keys=[]; reps=[]
    for start in range(0,len(rows),8):
        current=rows[start:start+8]
        ids,lengths=batch([r['ids'] for r in current],model.device)
        prediction=model.logits(ids,lengths)
        features=model.inspect(ids,lengths,(lengths-1)[:,None])
        for j,r in enumerate(current):
            scores=prediction[j,r['answer_ids']].cpu()
            key=(r['id'],r['variant'],r['probe']); keys.append(key)
            margin=float(scores[0]-scores[1])
            p0=float(scores.softmax(-1)[0]); gold=r['gold']
            stats.append(dict(id=key[0],variant=key[1],probe=key[2],label0=r['labels'][0],gold=gold,gold_margin=margin*(1-2*gold),margin0=margin,p0=p0,p_gold=p0 if gold==0 else 1-p0,correct=int(int(scores.argmax())==gold),tokens=len(r['ids'])))
            for name,branch in features.items():
                al=branch['probs'][j,0] # H,T
                val=branch['v'][j].repeat_interleave(2,1).float()
                for span,(a,b) in r['token_spans'].items():
                    w=al[:,a:b]
                    part=torch.einsum('ht,thd->hd',w,val[a:b]).flatten()
                    # Keep accumulation precision for the diagnostic partial projection.
                    effect=F.linear(part,model.attn.base.o_proj.weight.float()).norm()
                    reads.append(dict(id=key[0],variant=key[1],probe=key[2],branch=name,span=span,source=r['text'][slice(*r['spans'][span])].strip(),token_start=a,token_end=b,length=b-a,sep=len(r['ids'])-b,mass=float(w.sum(-1).mean()),write_l2=float(effect)))
            tail=model.attn.tail_write_current[j].detach().clone()
            if r['probe']=='decision':captures[(r['id'],r['variant'])]=(r,tail,margin)
            reps.append(tail.float().cpu().numpy())
    save_table(out/'probe_scores.csv',stats);save_table(out/'span_attention.csv',reads)
    np.savez(out/'step_features.npz',keys=np.asarray(keys),tail=np.array(reps))
    return captures

@torch.inference_mode()
def patch(model,stored,out):
    interventions=[];gen=torch.Generator(device=model.device).manual_seed(120107)
    for (case,v),(recv,y,before) in stored.items():
        if v not in ('weather','original'):continue
        donor_variant='original' if v=='weather' else 'weather'
        donor,d,other=stored[(case,donor_variant)]
        orig=stored[(case,'original')][0]; direction=1-2*orig['gold']
        ids,lens=batch([recv['ids']]*4,model.device)
        real=(d-y).float();noise=torch.randn(real.shape,device=model.device,generator=gen)
        noise-=noise.dot(real)*real/(real.square().sum()+1e-12)
        noise*=real.norm()/(noise.norm()+1e-12)
        # In either direction, transfer only the original +/- irrelevant-only edit delta.
        ctr=stored[(case,'irrelevant')][1]-stored[(case,'original')][1]
        deltas=torch.stack([real,noise,ctr if v=='original' else -ctr,torch.zeros_like(real)])
        after=model.logits(ids,lens,delta_fn=lambda x,l:deltas)[:,recv['answer_ids']].cpu()
        for method,score in zip(('tail_exchange','equal_norm_orthogonal','irrelevant_delta','zero'),after):
            margin=float(score[0]-score[1])
            interventions.append(dict(id=case,receiver=v,donor=donor_variant,method=method,logic_flips=orig['gold']!=stored[(case,'weather')][0]['gold'],orig_gold=orig['labels'][orig['gold']],donor_full_margin_delta=(other-before)*direction,before_margin=before*direction,after_margin=margin*direction,delta=(margin-before)*direction,write_delta_l2=float(real.norm())))
    save_table(out/'tail_patch.csv',interventions)

def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    df=pd.read_csv(out/'span_attention.csv'); wx=df[(df.id=='weather-00') & (df.variant=='original')]
    probes=['destination','weather','decision','guided_weather','guided_decision']
    cols=['route0','route1','weather0','weather1','bag0','bag1','trip']
    parts=[]
    for br in list(wx.branch.unique()):
        mat=wx[wx.branch==br].pivot(index='probe',columns='span',values='mass').loc[probes,cols].values
        parts.append((br,mat))
    fig,axes=plt.subplots(1,len(parts),figsize=(4.9*len(parts)+1,3.4),sharey=True,squeeze=False,layout='constrained')
    for ax,(br,mat) in zip(axes[0],parts):
        im=ax.imshow(100*mat,vmin=0,vmax=100*max(a.max() for _,a in parts),cmap='Blues',aspect='auto')
        ax.set_title(br.capitalize()+' branch' if len(parts)>1 else 'Original layer')
        names=['East route','West route','East rain','West sun','East bag','West bag','Trip']
        span_sizes=wx[wx.branch==br].groupby('span').length.first()
        labels=[f'{name} ({int(span_sizes[c])} tok)' for name,c in zip(names,cols)]
        ax.set_xticks(range(len(labels)),labels,rotation=34,ha='right')
        ax.set_yticks(range(5),['Destination','Local weather','Raw action','Weather | destination','Action | prior steps'])
    fig.colorbar(im,ax=list(axes[0]),label='Attention mass (%)',shrink=.85);fig.savefig(out/'weather_reads.png',dpi=300);fig.savefig(out/'weather_reads.pdf');plt.close(fig)
    saved=np.load(out/'step_features.npz');arr=saved['tail'];keys=saved['keys']
    # Select active coordinates on other stories, fix indices and scale across the three edits.
    other=(keys[:,0]!='weather-00') & np.char.startswith(keys[:,0],'weather-')
    coords=np.argsort(-np.mean(arr[other]**2,axis=0))[:12]
    views=[]
    for tag in ['original','weather','irrelevant']:
        idx=[np.flatnonzero(np.all(keys==[keys[0,0],tag,s],axis=1))[0] for s in probes]
        views.append(arr[idx][:,coords])
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.2),sharey=True,layout='constrained')
    lim=max(np.abs(v).max() for v in views)
    for ax,tag,val in zip(axes,['Original','Weather swap','Bag-color edit'],views):
        im=ax.imshow(val,vmin=-lim,vmax=lim,cmap='RdBu_r',aspect='auto')
        ax.set_xticks(range(len(coords)),coords,rotation=65,fontsize=7);ax.set_title(tag);ax.set_xlabel('Tail-write coordinate')
    axes[0].set_yticks(range(5),['Destination','Local weather','Raw action','Weather | destination','Action | prior steps'])
    fig.colorbar(im,ax=list(axes),label='Raw write',shrink=.85);fig.savefig(out/'weather_writes.png',dpi=300);fig.savefig(out/'weather_writes.pdf');plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',default='C');p.add_argument('--fp32',action='store_true');p.add_argument('--checkpoint',type=Path);p.add_argument('--tag',required=True);a=p.parse_args()
    torch.set_num_threads(4);out=OUT/a.tag;out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(TOKENIZER))
    rows=[tokenize(r,tok) for r in [*weather_cases(),*bob_cases()]]
    for r in rows:
        if r['id'].startswith('weather'):
            j=r['travel_city'];s=r['token_spans'];assert abs(s[f'weather{j}'][0]-s[f'bag{j}'][0])==2
    with (out/'input_tokens.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    run=dict(arm=a.arm,checkpoint=str(a.checkpoint),bob_source_sha256=hashlib.sha256(BOB_FILE.read_bytes()).hexdigest(),dtype='float32' if a.fp32 else 'bfloat16',zero_position_included_in_attention_normalization=True,device=torch.cuda.get_device_name(),raw_write=True)
    (out/'run.json').write_text(json.dumps(run,indent=2))
    model=start_model(a.arm,a.checkpoint,torch.float32 if a.fp32 else torch.bfloat16);print('probes',len(rows),flush=True)
    caps=measure(model,rows,out);patch(model,caps,out);figures(out);print('complete',out,flush=True)
if __name__=='__main__':main()
