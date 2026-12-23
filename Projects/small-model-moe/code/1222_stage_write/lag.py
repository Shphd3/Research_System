from run19 import *
import ast
import inspect
from replay import engine
def independently(n,f,ids):
    path=engine.R/'1220_pair/d384/src/v7_arch.py'
    src=path.read_text()
    node,=[a for a in ast.walk(ast.parse(src)) if isinstance(a,ast.FunctionDef) and a.name=='forward']
    text=ast.get_source_segment(src,node)
    text=text.replace('f, _ = self.ffn(','f = self.ffn(').replace('logits = self.head(self.nf(x))','return x')
    text=text.replace('if t == 0 or t in self.ref_set:', 'if t == 0 or (t in self.ref_set and t != omit):')
    a='sw = self.slot_gates[n - 2](xn).view(B, T, self.hkv, n).softmax(-1)'
    assert a in text
    text=text.replace(a,'''count = [0,1,2,4,7].index(t)+1
                    raw = self.slot_gates[count-2](xn).reshape(B,T,self.hkv,count)
                    if omit < t:
                        cutoff = [0,1,2,4,7].index(omit)
                        raw = torch.cat((raw[...,:cutoff],raw[...,cutoff+1:]),dim=-1)
                    sw = raw.softmax(-1)''')
    env=dict(f.__globals__);exec(text,env)
    q=Panel(n,ids)
    for t in [2,4,7]:
        env['omit']=t
        predicted=env['forward'](n,ids)
        err=(predicted-q.run(('drop',t,0,'KF'))).abs().max().item()
        print('original forward drop',t,'max hidden error',err,flush=True)
        assert err<1e-4
@torch.no_grad()
def compute(n,f,a,check):
    x=a[:,:-1];assert x.size(1)==128
    if check:independently(n,f,x)
    p=Panel(n,x)
    def loss(h):
        pr=n.head(n.nf(h[:,-32:])).log_softmax(-1)
        return -pr.gather(-1,a[:,-32:,None]).squeeze(-1)
    d={'ref':loss(p.true)}
    for t in [2,4,7]:
        x0,s,slots,_,_=p.snap[t-1]
        bank=p.snap[t][2];real=p.snap[t][1]
        assert torch.equal(s[-1],unit_rms(x0)) and len(real)==len(s)+1
        def xn(x,l):
            return n.n1[t](x+n.tokmix_alpha_attn[t]*n.tok_mixer_attn(t,l))
        assert torch.equal(xn(p.snap[t][0],real),p.u[t])
        for tag,u in [('D',xn(x0,s+[s[-1]])),('raw',p.u[t-1])]:
            k,v,F=p.gen(t,u,bank);orig=p.alt
            p.alt=lambda site:(k,F)
            d[tag+'one'+str(t)]=loss(p.run(('one',t,t,'KF')))
            p.alt=orig
            old=p.u[prev[t]];p.u[prev[t]]=u
            d[tag+'all'+str(t)]=loss(p.run(('rewrite',t,0,'KF')))
            p.u[prev[t]]=old
    return npdict(d)
if __name__=='__main__':
    n,f=boot('base-61036')
    print('windows',n.swa_loops,flush=True)
    for panel in ['pilot','main','hold']:
        target=O/(panel+'_lag.npz');assert not target.exists()
        a=gpu(np.load(O/(panel+'.npz'))['ids'])
        z=merge(target,[compute(n,f,a[i:i+32],panel=='pilot') for i in range(0,len(a),32)])
        raw=np.load(O/(panel+'_raw.npz'))
        for k,v in [('ref','ref'),('rawall2','n_rewrite2_KF')]:
            err=abs(raw[v]-z[k]).mean();print(panel,k,err,flush=True);assert err<1.e-4
        print('peak',torch.cuda.max_memory_allocated()/1e9,flush=True)
