"""Independent cross-check with per-group loops and inactive-expert accounting."""
import torch,torch.nn.functional as F
from transfer import create
from work_budget import main_cost
def validate():
    shape=dict(vocab=8192,dim=256,layers=4,heads=4,rank=128,span=256)
    prefix='aligned_grouped_32_'
    def setup(k):
        torch.manual_seed(831)
        arm=prefix+k+'_plain_bal_soft_dense'
        return create(arm,**shape).eval(),main_cost(dict(arm=arm,**shape))[0]
    m0,ref=setup('top')
    x=torch.randn(2,3,256)
    buf={}
    for k in ['firstst25','direct','refine','refinetop','refinedetach','refineabs','refinest100']:
        m,counts=setup(k)
        for name,p in m0.state_dict().items():
            assert torch.equal(p,m.state_dict()[name])
        assert counts['total']-ref['total']==(0 if k.startswith('first') else 90112)
        if k.endswith(('st25','st100')):
            assert counts['surrogate_train_mac']==3*704*256*2
        with torch.no_grad():
            enc=m.blocks[3].ffn;more=m.intra_extra_ffns[-1]
            a=m._grouped_moe_ffn(enc,x,x,1)
            b=m0._grouped_moe_ffn(m0.blocks[3].ffn,x,x,1)
            assert all(torch.equal(i,j) for i,j in zip(a,b))
            if k.startswith('first'):continue
            r=m.intra_refiners[-1].weight
            r.normal_(std=.03)
            m.intra_bias[-1].uniform_(-.6,.6)
            out=m._grouped_moe_ffn(enc,x,x,1)[0]
            d=m.route_diagnostics(x,1)
            zz=torch.cat([F.silu(v.w_gate(x))*v.w_up(x) for v in [enc,more]],dim=-1).reshape(6,4,32,11)
            W=torch.cat([v.w_down.weight for v in [enc,more]],1).reshape(256,4,32,11)
            l=m.intra_routers[1](x).reshape(6,32,4)
            scores=l+m.intra_bias[1]
            for j in range(6):
                p=scores[j].argmax(-1)
                z=torch.cat([zz[j,p[i],i] for i in range(32)])
                if k=='direct':
                    u=x.flatten(0,1)[j]
                    z=torch.cat((u,F.silu(u)))[:352]
                if k=='refineabs': z=z*(z.abs()>=z.abs().sort().values[-32])
                if k=='refinetop': z=z*(z>=z.sort().values[-32])
                v=(r@(z/(z.square().mean()+1e-5).sqrt())).view(32,4)
                torch.testing.assert_close(v,d['delta'].reshape(6,32,4)[j],atol=2.e-6,rtol=1.e-5)
                ans=0
                for i in range(32):
                    pp=int(p[i])
                    c=max([t for t in range(4) if t!=pp],key=lambda t:float(scores[j,i,t]+v[i,t]))
                    frac=(l[j,i,pp]-l[j,i,c]-v[i,c]).sigmoid()
                    ans+=frac*(W[:,pp,i]@zz[j,pp,i])+(1-frac)*(W[:,c,i]@zz[j,c,i])
                torch.testing.assert_close(ans,out.reshape(6,256)[j],rtol=1.e-5,atol=1.e-6)
            buf[k]=float(d['changed'].float().mean())
    print('verified decision rules, FFN values and budgets, changed fractions',buf)
if __name__=='__main__':validate()
