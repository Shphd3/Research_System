"""After-scan validation. Re-tokenize raw text and intervene in a full HF forward."""
import re, sys, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from stories import MODEL,save,sha
from analyze import read,write
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'1210_frozen_context_kv'))
from native import load_model,NativeForward

ARMS=['noop','Q','Pall','P04','P05','P07','P09']

class Audit(NativeForward):
    def attention(self,module,q,k,v,mask,**kwargs):
        out,other=self.native(module,q,k,v,mask,**kwargs)
        if module.layer_idx!=self.layer:return out,other
        # All seven copies have the same untouched prefix and question before this layer.
        n=len(self.donor)
        assert mask is None
        out=out.clone()
        q=q[:n,:,-1:]
        k=k[:n].repeat_interleave(2,dim=1)
        v=v[:n].repeat_interleave(2,dim=1)
        out[n:2*n,-1]=F.scaled_dot_product_attention(q[self.donor],k,v).squeeze(2)
        a=torch.einsum('nhd,nhsd->nhs',q.squeeze(2),k).div(128**.5).softmax(-1)
        sub=a.gather(-1,self.ij)
        assert torch.equal(self.ij[self.donor],self.ij.flip(-1))
        ratio=sub[self.donor].flip(-1)
        scale=sub.sum(-1,keepdim=True)/ratio.sum(-1,keepdim=True)
        updated=a.scatter(-1,self.ij,ratio*scale)
        self.obs=sub.cpu().numpy()
        self.mass_err=(a.sum(-1)-updated.sum(-1)).abs().max().item()
        z=torch.einsum('nhs,nhsd->nhd',updated,v)
        out[n*2:n*3,-1]=z
        for block,h in enumerate((4,5,7,9),3):
            out[block*n:(block+1)*n,-1,h]=z[:,h]
        return out,other

@torch.inference_mode()
def main(root,dest):
    dest.mkdir(exist_ok=False)
    tic=time.time()
    torch.backends.cuda.matmul.allow_tf32=False
    model,impl=load_model(MODEL)
    model=model.float()
    rows=[json.loads(line) for line in (root/'inputs/full.jsonl').read_text().splitlines()]
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    enc=lambda x:tok.encode(x,add_special_tokens=False).ids
    orig,m=read(root/'full','direct')
    check=[]
    rule_err=[]
    for k in range(0,len(rows),8):
        texts=[p for r in rows[k:k+8] for p in r['texts']['direct'][:4]]
        seq=[enc(x) for x in texts]
        targets=[]; pairs=[]; slots=[]
        for b,p in enumerate(texts):
            facts=re.findall(r"(\w+) put her (\w+) in the (\w+) locker\.",p)
            who,what=re.search(r"Where is (\w+)'s (\w+)\?",p).groups()
            evidence=sorted([(obj!=what,shade,obj) for person,obj,shade in facts if person==who])
            assert [x[0] for x in evidence]==[False,True]
            donor=texts.index(p.replace("Where is "+who+"'s "+what+"?","Where is "+who+"'s "+evidence[1][-1]+"?"))
            pairs.append(donor)
            ids=[enc(' '+shade)[0] for _,shade,obj in evidence]
            targets.append(ids)
            slots.append([seq[b].index(i) for i in ids])
        n=len(texts)
        pos=torch.tensor(slots,device='cuda')[:,None,:].expand(-1,16,-1)
        input_ids=torch.tensor(seq,device='cuda').repeat(len(ARMS),1)
        for layer in (19,22):
            with Audit(model,impl,capture_qkv=False) as f:
                f.donor=torch.tensor(pairs,device='cuda')
                f.ij=pos; f.layer=layer
                h=f.forward(input_ids)[:,-1]
            assert f.mass_err<1e-5
            scores=model.lm_head(h).view(len(ARMS),n,-1)
            assert scores.isfinite().all()
            local=scores.gather(2,torch.tensor(targets,device='cuda')[None].expand(len(ARMS),-1,-1))
            marg=(local[:,:,0]-local[:,:,1]).cpu().numpy()
            top=scores.argmax(-1).cpu().numpy()
            for b in range(n):
                z=4*k+b
                g,c=[list(orig['cids'][z]).index(i) for i in targets[b]]
                assert (g,c)==(orig['gold'][z],orig['competitor_item'][z])
                for a,op in enumerate(ARMS):
                    j=m['columns'].index(f'{layer}/item/{op}') if a else None
                    before=orig['base'][z] if not a else orig['scores'][z,j]
                    original_top=orig['base_top'][z] if not a else orig['top'][z,j]
                    diff=before[g]-before[c]-marg[a,b]
                    assert abs(diff)<.005
                    check.append(dict(q=z,L=layer,arm=op,D=marg[0,b]-marg[a,b],base=marg[0,b],
                                      margin=marg[a,b],abs_err=abs(diff),top_matches=int(original_top==top[a,b]),
                                      top=int(top[a,b]),mass_err=f.mass_err))
                for head in (4,5,7,9):
                    raw=f.obs[b,head]
                    w,r=orig['obs_item'][z,layer,head,:2]
                    assert abs(raw.sum()-w)<1e-5 and abs(raw[0]/raw.sum()-r)<1e-5
        # Entire fact prefix before the rule must be exactly unchanged across versions.
        rule=[enc(s) for row in rows[k:k+8] for s in row['texts']['rule']]
        with NativeForward(model,impl) as rd:
            rd.forward(torch.tensor(rule,device='cuda'))
        delta=torch.stack([(v[::2,:,:36]-v[1::2,:,:36]).abs().max()
                           for _,K,V in rd.qkv.values() for v in (K,V)]).max().item()
        assert delta==0
        rule_err.append(delta)
        print(k+8,round(time.time()-tic,2),flush=True)
    write(dest/'audit.csv',check)
    report=dict(n=len(check),max_err=float(max(t['abs_err'] for t in check)),
                top_mismatch=int(sum(1-t['top_matches'] for t in check)),rule_prefix_err=max(rule_err),
                mass_err=max(t['mass_err'] for t in check),seconds=time.time()-tic,script=sha(__file__))
    save(dest/'receipt.json',report)
    print(report)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
