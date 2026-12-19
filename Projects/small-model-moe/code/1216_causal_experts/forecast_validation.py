"""Cross-check forecast gates by walking real-size groups in temporal order, outside the mixin."""
import torch
from transfer import create
from decide import f8,f9,FIELDS
from util import HERE,json

def validate():
    common=dict(vocab=8192,dim=256,span=256,heads=4,layers=4,rank=128)
    for tag,fn in [('f8',f8),('f9',f9)]:
        names=sum(json.load(open(HERE/'recipes'/(tag+'.json')))['queues'],[])
        result=fn({a:dict(arm=a,**{k:1. for k in FIELDS}) for a in names})
        assert result['main'] is None
    for offset in (0,1,4):
        torch.manual_seed(3481)
        m=create('aligned_grouped_32_fcsplitd'+str(offset)+'c10_plain_bal_soft_dense',**common).eval()
        with torch.no_grad():
            m.intra_forecasters[-1].weight.normal_(std=.02)
            m.intra_bias[-1].uniform_(-.5,.5)
        v=torch.randn(2,12,m.dim)
        a=m.route_diagnostics(v,1)
        b=m.intra_bias[-1]
        L=m.intra_routers[-1](v).view(2,12,32,4)
        Z=m.intra_forecasters[-1](v).view(2,12,32,4)
        for t in range(12):
            g=L[:,t];c=Z[:,t-offset] if t>=offset else torch.zeros_like(g)
            p=(g+c+b).argmax(-1)
            bi,gi=torch.meshgrid(torch.arange(2),torch.arange(32),indexing='ij')
            q=g-c+b
            q[bi,gi,p]=-torch.inf
            child=q.argmax(-1)
            l=g[bi,gi,p]-g[bi,gi,child]+c[bi,gi,p]+c[bi,gi,child]-2*c.mean(-1)
            r=l.sigmoid()
            expected=torch.zeros_like(g)
            expected[bi,gi,p]=r;expected[bi,gi,child]=1-r
            torch.testing.assert_close(a['gate'][:,t],expected,rtol=1e-5,atol=2.e-6)
        forecast_err=Z[:,:12-offset]-Z[:,:12-offset].mean(-1,keepdim=True)
        cur=L[:,offset:]-L[:,offset:].mean(-1,keepdim=True)
        torch.testing.assert_close(a['error'],(forecast_err-cur).square().sum()/cur.square().sum())
        print('verified delay',offset)
if __name__=='__main__':validate()
