from run19 import *
@torch.no_grad()
def compute(n,a):
    p=Panel(n,a[:,:-1]);out={}
    for t in (2,4,7):
        for delay in (range(1,4) if t>2 else [1]):
            j=t-delay
            x,s=p.snap[j][:2]
            trim=n.n1[t](x+n.tokmix_alpha_attn[t]*n.tok_mixer_attn(t,s))
            for tag,u in [('raw',p.u[j]),('trim',trim)]:
                k,v,f=p.gen(t,u,p.snap[t][2])
                orig=p.alt
                p.alt=lambda site:(k,f)
                h=p.run(('one',t,t,'KF'))
                p.alt=orig
                log=n.head(n.nf(h[:,-32:])).log_softmax(-1)
                out[f'{tag}_{t}_{delay}']=-log.gather(-1,a[:,-32:,None]).squeeze(-1)
    return npdict(out)
if __name__=='__main__':
    n,f=boot('base-61036')
    for panel in ['pilot','main','hold']:
        dest=O/(panel+'_age.npz');assert not dest.exists()
        a=gpu(np.load(O/(panel+'.npz'))['ids'])
        z=merge(dest,[compute(n,a[i:i+32]) for i in range(0,len(a),32)])
        with np.load(O/(panel+'_lag.npz')) as lag:
            for t in (2,4,7):
                err=abs(lag['rawone'+str(t)]-z[f'raw_{t}_1']).mean()
                print(panel,t,err,flush=True);assert err<1.e-4
        print('peak',torch.cuda.max_memory_allocated()/1e9,flush=True)
