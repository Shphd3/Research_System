"""Portable S3 inference. Requires Python, NumPy and PyTorch 2.8. No model or text downloads."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from torch.nn import functional as F
from tiny import LM, Expert, objective
from world import World, VOCAB, JOBS, TOWNS, TOOLS, WARM, TARGETS, ANSWER
from packed import PackedTop1

G=[0.,.5,.75,1.,1.125,1.25,1.5,2.]
NAMES=['plain2','plain1','local1','local2','whole','packed']
def scores(z,w):
    return float(objective(z.double(),w))
@torch.no_grad()
def execute(folder):
    torch.set_num_threads(2)
    ckpt=np.load(Path(folder)/'model.npz',allow_pickle=False)
    sd={k:torch.from_numpy(ckpt[k]) for k in ckpt.files}
    model=LM().eval()
    model.adapter=Expert('v',sd['adapter.router'])
    model.load_state_dict(sd,strict=True)
    w=World(14101,'cpu')
    ids=w.bank[w.stream[WARM:WARM+8].flatten()]
    recent=torch.bincount(w.stream[WARM:WARM+8].flatten()//4,minlength=192)
    full=w.bank[:,:-1]
    base=model(full)
    part=model.adapter
    layer=model.layers[1]
    W=layer.v.weight
    E,R=part.D,part.router
    model.adapter=None
    class Ref(torch.nn.Module):
        def __init__(self,k,g,both=False):
            super().__init__()
            self.k=k
            self.scale=g
            self.share=g if both else 1.
        def forward(self,x):
            a=F.linear(F.layer_norm(x,(96,)),R)
            if self.k==1:
                p=F.one_hot(a.argmax(-1),4).to(x)
            else:
                val,idx=a.topk(2,-1)
                p=torch.zeros_like(a).scatter(-1,idx,val.softmax(-1))
            y=F.linear(x,W*self.share)
            for i in range(4):
                y=y+p[:,:,i,None]*F.linear(x,self.scale*E[i])
            return y
    chosen={}
    for name,k,whole in [('local1',1,False),('local2',2,False),('whole',2,True)]:
        losses=[]
        for g in G:
            layer.v=Ref(k,g,whole)
            losses.append(scores(model(ids[:,:-1]),ids))
        chosen[name]=min(G,key=lambda g:(losses[G.index(g)],abs(1-g),g))
    methods=[Ref(2,1.),Ref(1,1.),Ref(1,chosen['local1']),Ref(2,chosen['local2']),
             Ref(2,chosen['whole'],True),PackedTop1(W,E,R,chosen['local1'])]
    preds={};cachecheck={}
    for name,fn in zip(NAMES,methods):
        layer.v=fn
        logits=model(full)
        if name=='plain2':
            assert (base-logits).abs().max()<1e-4
        if name=='local1':local=logits
        if name=='packed':
            err=float((logits-local).abs().max())
            eq=int((logits.argmax(-1)!=local.argmax(-1)).sum())
            st=None;out=[]
            for i in range(TARGETS):
                z,st=model(full[:,i:i+1],past=st,cache=True)
                out.append(z)
            z=torch.cat(out,1)
            cachecheck=dict(folded_max=err,folded_flip=eq,cached_max=float((logits-z).abs().max()),
                       cached_flip=int((logits.argmax(-1)!=z.argmax(-1)).sum()),targets=full.numel())
            assert max(err,cachecheck['cached_max'])<.002
        preds[name]=logits[:,ANSWER].softmax(-1)
    records=[]
    for cell in range(192):
        answer=TOOLS[w.answers[cell]]
        for h in range(4):
            j=cell*4+h
            text=' '.join(VOCAB[k]for k in w.text[cell,h,1:ANSWER+1]).replace(' ,',',')
            assert len(text.split()) and VOCAB[w.text[cell,h,ANSWER+1]]==answer
            idx=VOCAB.index(answer)
            by={}
            for name,p in preds.items():
                top=int(p[j].argmax())
                by[name]=[float(p[j,idx]),VOCAB[top],float(p[j,top])]
            records.append(dict(cell=cell,form=h,town=TOWNS[cell//16],job=JOBS[cell%16],answer=answer,
                default=TOOLS[cell%16],mixed=int(w.exposures[cell]),calibration=int(recent[cell]),prefix=text,by=by))
    return dict(seed=14101,scales=chosen,errors=cachecheck,examples=records)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description='Replay an English next-token prediction. Synthetic world 14101.')
    cli.add_argument('--cell',type=int,default=80,choices=range(192),metavar='0..191')
    cli.add_argument('--form',type=int,default=3,choices=range(4))
    cli.add_argument('--save',type=Path)
    args=cli.parse_args()
    out=execute(Path(__file__).parent)
    e=out['examples'][4*args.cell+args.form]
    print(e['prefix'],'…',e['answer'], '  |  exposures',e['mixed'],'calibration',e['calibration'])
    for k,(prob,top,p) in e['by'].items():print(f'{k:12s} answer {prob:7.3%}    top {top:12s} {p:7.3%}')
    print('scales',out['scales'],'checks',out['errors'])
    if args.save:args.save.write_text(json.dumps(out,indent=1)+'\n')
