from pathlib import Path
import hashlib,json,os,sys
import numpy as np,torch
from byte_join import ByteJoin
P=Path(__file__).resolve().parent; R=P.parent/'1126_sae_feature_clusters'; N=R/'night_overlap'
class OnlineTeacher:
    def __init__(self):
        # Share the extraction code and exact frozen BF16 tensors with the representation audit.
        sys.path.insert(0,str(P.parent/'1123_four_leaf/scaling_1124/three_models'))
        import importlib.util
        spec=importlib.util.spec_from_file_location('qwen_extract',(P.parent/'1123_four_leaf/scaling_1124/three_models/model.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        model=P/'runtime/model'; mod.spec[2].update(model=str(model),layer=23,sae=str(P/'runtime/sae/layer23.sae.pt'))
        os.environ['QWEN_TEACHER_DIR']=str(model)
        import byte_join
        byte_join.TT=model/'tokenizer.json'
        self.join=ByteJoin();self.net=mod.Runner(2);self.blocks=self.net.model.layers
        for i,b in enumerate(self.blocks):self.net.mount(b,f'layers.{i}');b.requires_grad_(False)
        self.embed=self.net.tensor('model.language_model.embed_tokens.weight');w=mod.sae(2)
        self.enc=w['W_enc'].float();self.bias=w['b_enc'].float()
        from tree import node_deltas
        self.node_deltas=node_deltas
        with np.load(P/'teacher_map.npz') as mapped:
            self.tree={k:torch.as_tensor(mapped[k],device='cuda') for k in ('leaf','weight')}
    @torch.no_grad()
    def __call__(self,x):
        n,l=x.shape;out=torch.zeros((n,l,16),device='cuda');records=[]
        for i,row in enumerate(x.cpu().numpy()):
            for ids,dst,src in self.join.join(row):
                if len(src):records.append((ids,i,dst,src))
        records.sort(key=lambda r:len(r[0]))
        for start in range(0,len(records),4):
            part=records[start:start+4];size=max(len(r[0]) for r in part)
            inp=torch.zeros((len(part),size),device='cuda',dtype=torch.long)
            for i,(seq,_,_,_) in enumerate(part):inp[i,:len(seq)]=torch.as_tensor(seq,device='cuda')
            h=torch.nn.functional.embedding(inp,self.embed);pos=torch.arange(size,device='cuda');pid=pos[None,None,:].expand(3,len(inp),-1)
            rot=self.net.rot(h,pid);mask=torch.triu(torch.full((size,size),-float('inf'),device='cuda',dtype=h.dtype),diagonal=1)[None,None]
            for b in self.blocks:h=b(h,position_embeddings=rot,position_ids=pid[0],attention_mask=mask if b.layer_type=='full_attention' else None)
            for i,(_,row,dst,src) in enumerate(part):
                for offset in range(0,len(src),128):
                    ix=src[offset:offset+128];loc=dst[offset:offset+128]
                    v,j=(h[i,ix].float()@self.enc.T+self.bias).topk(50)
                    out[row,loc,:15]=self.node_deltas(j,v.relu(),self.tree)
                    out[row,loc,15]=1
        if not torch.isfinite(out).all():raise FloatingPointError('nonfinite teacher votes')
        return out
