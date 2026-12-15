"""Controlled natural-language next-token prediction. Structural fields never enter the model."""
import hashlib
import numpy as np
import torch

JOBS='carpenter painter baker gardener sailor tailor farmer potter nurse mason photographer cook musician plumber librarian mechanic'.split()
TOOLS='hammer brush flour shovel compass needle rake clay medicine bricks camera pan violin wrench book drill'.split()
TOWNS='Alder Brook Cedar Dale Elm Finch Glen Haven Ivy Juniper Kent Linden'.split()
# With word-level tokens, even the exceptional continuations use the same 16 familiar objects.
COMBOS=[('visits','receives'),('visits','collects'),('enters','receives'),('enters','collects')]
def sentence(role,town,item,temp):
    v,d=COMBOS[temp]
    return f'<bos> In {TOWNS[town]} , the {JOBS[role]} {v} the depot and {d} the {TOOLS[item]} . <eos>'.split()
VOCAB=sorted(set(JOBS+TOOLS+TOWNS+sum((sentence(0,0,0,i)for i in range(4)),[])))
IDX={k:i for i,k in enumerate(VOCAB)}
BATCH=64
TARGETS=14
ANSWER=11
WARM=256
MIX=640
REPLAY=128
EVAL_EVERY=64
def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr,dtype='<i8').tobytes()).hexdigest()

class World:
    def __init__(self,seed,device='cuda',count=1024,shuffle_ranks=False,variant='conflict'):
        self.seed,self.device,self.count=seed,device,count
        r=np.random.default_rng(seed)
        rare=[]
        for t in range(12):
            rare.extend((16*t+r.choice(16,3+(t%2),replace=False)).tolist())
        self.rare=r.permutation(rare)
        self.reg=np.setdiff1d(np.arange(192),self.rare)
        self.preferred=np.arange(192)%16
        alt=r.integers(1,16,12)
        ans=self.preferred.copy()
        for x in self.rare:
            ans[x]=(x%16+alt[x//16])%16
        if variant=='aligned':ans=self.preferred.copy()
        self.answers=ans
        z=np.array([[list(map(IDX.get,sentence(x%16,x//16,int(ans[x]),i)))for i in range(4)]for x in range(192)],dtype=np.int64)
        assert z.shape==(192,4,15) and all(z[x,0,ANSWER+1]==IDX[TOOLS[ans[x]]] for x in range(192))
        self.text=z
        self.bank=torch.as_tensor(z.reshape(-1,15),device=device)
        prob=np.arange(1,43)**(-.8)
        prob=prob/prob.sum()
        if shuffle_ranks:prob=prob[::-1]
        self.prob=prob
        # The same base document stream and an independently drawn permutation of exception slots.
        # Increasing count retains the first count slots, the rule and all non-replaced sentences.
        size=(WARM+MIX+REPLAY)*BATCH
        seq=r.choice(self.reg,size)
        tmp=r.integers(0,3,size)
        slots=r.permutation(MIX*BATCH)+WARM*BATCH
        exc=r.choice(self.rare,MIX*BATCH,p=prob)
        seq[slots[:count]]=exc[:count]
        self.exposures=np.bincount(seq[WARM*BATCH:(WARM+MIX)*BATCH],minlength=192)
        assert self.exposures[self.rare].sum()==count
        self.stream=torch.as_tensor((4*seq+tmp).reshape(-1,BATCH),device=device)
        self.disc=torch.as_tensor(4*r.choice(self.reg,(3,BATCH))+r.integers(0,3,(3,BATCH)),device=device)
        self.rare_t=torch.tensor(self.rare.copy(),device=device)
        self.reg_t=torch.tensor(self.reg,device=device)
        self.prob_t=torch.as_tensor(prob.copy(),dtype=torch.float32,device=device)
        assert (self.bank[self.stream][:,:,0]==IDX['<bos>']).all()
        assert torch.all(self.bank[self.stream][:,:,-1]==IDX['<eos>'])
        assert int(torch.isin(self.stream[:WARM]//4,self.rare_t).sum())==0
        assert int(torch.isin(self.stream[WARM+MIX:]//4,self.rare_t).sum())==0
    def manifest(self):
        st=self.stream.cpu().numpy()
        return dict(seed=self.seed,roles=JOBS,tools=TOOLS,towns=TOWNS,words=VOCAB,rare=self.rare.tolist(),
                    answers=self.answers.tolist(),exposures=self.exposures.tolist(),bank=digest(self.text),
                    stream=digest(st),discovery=digest(self.disc.cpu().numpy()),probs=self.prob.tolist(),
                    actual_rare_count=self.count,templates=COMBOS,batch=BATCH,targets=TARGETS,answer_label_pos=ANSWER,
                    warm_steps=WARM,mixed_steps=MIX,ordinary_steps=REPLAY,eval_every=EVAL_EVERY,
                    sample=[' '.join(VOCAB[k]for k in self.text[j,0]) for j in [int(self.rare[0]),next(int(x) for x in self.reg if x%16==self.rare[0]%16)]])
