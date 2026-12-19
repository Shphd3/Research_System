"""Separate evidence from depot and product in D11. Annotation use is diagnostic only."""
from transfer import create
from util import *
import torch
import torch.nn.functional as F

@torch.no_grad()
def run():
    path=ROOT/'d11'/'s1821_dual_4_fact_info4'
    c=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    m=create(**c['config']['arch'])
    m.load_state_dict(c['model'])
    m.cuda().eval()
    folder=ROOT/'corpus_partial21'
    def get(split):
        return [torch.tensor(np.load(folder/(split+k+'.npy')).astype('int64'),device='cuda') for k in ('','_meta')]
    tx,tm=get('train')
    x,meta=get('dev')
    keep=meta[:,0]==4
    examples={'rare_train':(tx[tm[:,0]==2][:2048],tm[tm[:,0]==2][:2048]),'hard':(x[keep],meta[keep]),'control':(x[keep.roll(1)],meta[keep.roll(1)])}
    out={}
    for k,(row,b) in examples.items():
        n=len(row)
        xx=row[:,:-1];p=b[:,1];idx=torch.arange(n,device=xx.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=m.encode(xx);raw=m.lm_head(h).float()
            actual=m.route(xx,h,raw=raw)[idx,p-1]
        info=-raw[:,:-1].log_softmax(-1).gather(-1,xx[:,1:,None]).squeeze(-1)
        info=F.pad(info.clamp(0.,12.),(1,0))
        keep=torch.arange(xx.shape[1],device=xx.device)[None,:]<p[:,None]
        scores=(m.scale*m.selector(xx)+m.salience*info[...,None]).masked_fill(~keep[...,None],-torch.inf)
        mass=scores.flatten(1).softmax(-1).view_as(scores).sum(-1)
        def compute(z):
            g=z.logsumexp(1).softmax(-1)
            prob=m.correct(raw[idx,p-1],h[idx,p-1],g[:,1:])
            return float((prob.argmax(-1)==row[idx,p]).float().mean())
        assert torch.allclose(actual,scores.logsumexp(1).softmax(-1),atol=1.e-5)
        fixed=scores.clone()
        fixed[idx,p-5]-=m.salience*info[idx,p-5,None]
        cut=scores.clone();cut[idx,p-5]=-torch.inf
        out[k]=dict(n=n,site_info=float(info[:,2].mean()),item_info=float(info[idx,p-5].mean()),
                    site_mass=float(mass[:,2].mean()),item_mass=float(mass[idx,p-5].mean()),
                    original=compute(scores),suppress_item_info=compute(fixed),suppress_all_item=compute(cut))
        print(k,out[k])
    dest=ROOT/'d11_surprise'
    dest.mkdir()
    save(dest/'result.json',out);shutil.copy(HERE/'surprise.py',dest/'surprise.py')
    seal(dest,dict(kind='frozen ablation',ckpt=sha(path/'final.pt')))
if __name__=='__main__':run()
