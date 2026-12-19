"""Offline, label-free demonstration of the two-path tiny English LM."""
from pathlib import Path
import argparse,hashlib,json,math
import torch
import numpy as np
from expert import Predictor

def read(folder,device):
    from tokenizers import Tokenizer
    folder=Path(folder)
    spec=json.loads((folder/'forecast.json').read_text())
    for name,value in spec['hashes'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=value:
            raise ValueError('Unexpected checksum for '+name)
    arm=str(spec['arch'].get('arm',''))
    body=arm.removeprefix('aligned_')
    if body.startswith('fair_top_plain_'):
        _,_,_,balance,head=body.split('_',4)
    else:balance=None;head=body
    if head.startswith('hybrid_'):
        from hybrid import Hybrid
        parent=Hybrid
    elif head.startswith('study_'):
        from study import Study
        parent=Study
    elif head.startswith('operator_'):
        from operator_memory import OperatorMemory
        parent=OperatorMemory
    else:parent=Predictor
    cfg=dict(spec['arch'],arm=head)
    if balance is not None:
        from fair_layers import FairLayers
        class Restored(FairLayers,parent):pass
        m=Restored(**cfg)
        m.install_fair(style='top',feature='plain',balance=balance)
        m.head_arm=head
        m.arm=arm
    else:m=parent(**cfg)
    with np.load(folder/'weights.npz',allow_pickle=False) as archive:
        w={k:torch.from_numpy(archive[k]) for k in archive}
    w['lm_head.weight']=w['tok_emb.weight']
    m.load_state_dict(w,strict=True)
    m.to(device).eval()
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'));tok.no_truncation()
    if tok.get_vocab_size()!=m.vocab:raise ValueError('Mismatched tokenizer')
    return m,tok,spec

def _eval_last(m,ids,bias,disable=(),is_study=False):
    x=torch.tensor([ids],device=m.tok_emb.weight.device,dtype=torch.long)
    sg=None
    if is_study:
        _,(base,gate,a),info=m.traces(x,disable=disable)
        if info.get('r') is not None:sg=info['r'][0,-1].tolist()
    else:
        base,gate,a=m.predict(x,disable=disable)
    public=base[0,-1].exp()
    if gate is None:
        g=public.new_ones((1,))
        address=public.new_zeros((len(ids),))
        return public,g,address,public,sg
    g=gate[0,-1].clone()
    g[1:]*=math.exp(bias);g/=g.sum()
    address=(a[0,:,-1,:]*g[1:,None]).sum(0)
    joint=(g[0]*public).scatter_add(0,x[0],address)
    return joint,g,address,public,sg

def last(m,ids,bias,disable=()):
    return _eval_last(m,ids,bias,disable=disable,is_study=False)[:4]

@torch.inference_mode()
def forecast(m,tok,text,steps=1,top=5,mode='raw',cached=True):
    if not (1<=steps<=m.span and 1<=top<=m.vocab):raise ValueError('Invalid steps or top count')
    if mode not in ('raw','fixed','public','no_edit'):raise ValueError(mode)
    ids=tok.encode(text,add_special_tokens=False).ids
    if not ids:raise ValueError('Please give a nonempty English prefix.')
    remove=max(0,len(ids)+steps-1-m.span)
    ids=ids[remove:]
    initial=list(ids)
    bias=-1. if mode=='fixed' else 0.
    head=str(getattr(m,'head_arm',getattr(m,'arm','')))
    is_study=head.startswith('study_')
    operator=head.startswith('operator_')
    disable=(('study' if is_study else 'salient' if operator else 'edit'),) if mode=='no_edit' else ()
    if cached:
        from stream import Decoder
        d=Decoder(m,1,bias=bias,edit=(mode!='no_edit'))
        def step(i):
            x=torch.tensor([i],device=m.tok_emb.weight.device,dtype=torch.long)
            p,g,a,b=d.step(x)
            addr=(a[0]*g[0,1:,None]).sum(0) if a.shape[1] else b.new_zeros((a.shape[2],))
            sg=d.study_gate[0].tolist() if d.study_gate is not None else None
            if operator and d.operator_gate is not None:sg=d.operator_gate[0].tolist()
            return p[0],g[0],addr,b[0],sg
        for idx in ids:result=step(idx)
    path=[]
    for t in range(steps):
        if not cached:result=_eval_last(m,ids,bias,disable=disable,is_study=(is_study or operator))
        elif t:result=step(ids[-1])
        p,g,a,public,sg=result
        if mode=='public':
            p=public
            g=torch.zeros_like(g)
            g[0]=1.
            a=torch.zeros_like(a)
        if not torch.allclose(p.sum(),p.new_tensor(1.),atol=2e-5):raise ArithmeticError('Mass not conserved')
        probs,ix=p.topk(top)
        details=[]
        for value,i in zip(probs.tolist(),ix.tolist()):
            target_positions=[j for j,k in enumerate(ids) if k==i]
            seen=sum(float(a[j]) for j in target_positions)
            word=float(public[i]*g[0])
            assert abs(value-seen-word)<2e-5
            details.append(dict(id=i,text=tok.decode([i]),p=value,vocab=word,address=seen,
                          positions=target_positions))
        entry=dict(input_length=len(ids),gate=g.tolist(),next=details)
        if sg is not None:entry['operator_gate' if operator else 'study_gate']=sg
        path.append(entry)
        ids.append(int(ix[0]))
    return dict(mode=mode,discarded_left_tokens=remove,used_prefix=tok.decode(initial),
                greedy_completion=tok.decode(ids[len(initial):]),steps=path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix',help='English text. Leave off the final blank if predicting a space-prefixed token.')
    p.add_argument('--model',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--mode',choices=['raw','fixed','public','no_edit'],default='raw')
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--top',type=int,default=5)
    p.add_argument('--device',default='cpu',choices=['cuda','cpu'])
    p.add_argument('--full',action='store_true',help='Recompute the entire prefix at each step.')
    p.add_argument('--sparse',action='store_true',help='Compute only selected rows for a trained plain FFN MoE.')
    args=p.parse_args()
    torch.set_num_threads(1)
    m,tok,_=read(args.model,args.device)
    if args.sparse:
        if not hasattr(m,'fair_style'):p.error('--sparse requires a plain FFN MoE')
        from sparse_dispatch import enable_sparse
        enable_sparse(m)
    report=forecast(m,tok,args.prefix,args.steps,args.top,args.mode,not args.full)
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
if __name__=='__main__':main()
