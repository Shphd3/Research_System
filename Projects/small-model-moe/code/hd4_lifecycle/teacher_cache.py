"""Read-only native Oracle route replay and Qwen3.5 construction-coverage strata."""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
from inputs import ORACLE, DATA, SEQ, EXP, TEACHER_BUILD, TOK_SHA, chosen, digest, write_npz

sys.path.insert(0,str(ORACLE))
from teacher import OnlineTeacher

class Capture(OnlineTeacher):
    @torch.no_grad()
    def measure(self, x, count):
        n,l=x.shape
        result=torch.zeros((n,l,16),device='cuda')
        coverage=torch.full((n,l,3),-1,dtype=torch.float32,device='cuda')
        records=[]
        for i,row in enumerate(x):
            for ids,dst,src in self.join.join(row):
                if len(src): records.append((ids,i,dst,src))
        records.sort(key=lambda r:len(r[0]))
        for start in range(0,len(records),4):
            part=records[start:start+4]
            size=max(len(record[0]) for record in part)
            inp=torch.zeros((len(part),size),device='cuda',dtype=torch.long)
            for i,(seq,_,_,_) in enumerate(part):
                inp[i,:len(seq)]=torch.as_tensor(seq,device='cuda')
            h=torch.nn.functional.embedding(inp,self.embed)
            pos=torch.arange(size,device='cuda')
            pid=pos[None,None,:].expand(3,len(inp),-1)
            rot=self.net.rot(h,pid)
            mask=torch.triu(torch.full((size,size),-float('inf'),device='cuda',dtype=h.dtype),diagonal=1)[None,None]
            for block in self.blocks:
                h=block(h,position_embeddings=rot,position_ids=pid[0],
                        attention_mask=mask if block.layer_type=='full_attention' else None)
            for i,(_,row,dst,src) in enumerate(part):
                for offset in range(0,len(src),128):
                    ix=src[offset:offset+128]
                    loc=dst[offset:offset+128]
                    v,j=(h[i,ix].float()@self.enc.T+self.bias).topk(50)
                    value=v.relu()
                    total=value.sum(1).clamp_min(1e-12)
                    result[row,loc,:15]=self.node_deltas(j,value,self.tree)
                    result[row,loc,15]=1
                    coverage[row,loc]=torch.stack([(value*(count[j]>=20)).sum(1)/total,
                        (value*(count[j]==0)).sum(1)/total,(value*(count[j]<20)).sum(1)/total],1)
        return result.cpu().numpy(),coverage.cpu().numpy()

def main(out):
    assert digest(DATA/'EVAL_tokens.npy')==TOK_SHA
    indices=np.load(TEACHER_BUILD,mmap_mode='r')
    counts=np.bincount(indices.reshape(-1),minlength=32768)
    print('Confirmed teacher graph features',int((counts>=20).sum()),'unseen',int((counts==0).sum()),flush=True)
    count=torch.as_tensor(counts,device='cuda')
    teacher=Capture()
    print('Loaded exact Qwen3.5 teacher',flush=True)
    for split in ('DEV','EVAL'):
        tokens=np.load(DATA/f'{split}_tokens.npy',mmap_mode='r')[:-1].reshape(1024,SEQ)
        seqs, offsets=chosen(split)
        # Measure the shared probe first. The rest supplies full-EVAL coverage.
        groups=[('probe',seqs)]
        if split=='EVAL':
            groups+= [('rest',np.setdiff1d(np.arange(1024),seqs))]
        for label, rows in groups:
            cache=out/f'teacher_{split}_{label}.npz'
            if cache.is_file():continue
            routes=[]; cov=[]
            for start in range(0,len(rows),8):
                ids=rows[start:start+8]
                r,c=teacher.measure(tokens[ids],count)
                # First independent history check uses the original teacher implementation.
                if start==0 and label=='probe':
                    expected=teacher(torch.as_tensor(tokens[ids[:1]].copy(),device='cuda',dtype=torch.long))
                    # Different packed batch may perturb BF16 scores. Routes are checked against native checkpoint loss downstream.
                    old=expected.cpu().numpy()
                    print(split,'native byte-join fraction',float(old[...,15].mean()),
                          'score mean abs error',float(np.abs(old-r[:1]).mean()),flush=True)
                routes.append(r)
                cov.append(c)
                if start%64==0:print(split,label,min(start+8,len(rows)),len(rows),flush=True)
            write_npz(cache,seq_ids=rows,votes=np.concatenate(routes),coverage=np.concatenate(cov))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    main(args.out)
