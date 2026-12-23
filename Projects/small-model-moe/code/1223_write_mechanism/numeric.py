from probe import *
import inspect,textwrap,types
def audit(n,fn,x):
    x2=x.clone();x2[:,-8:]=1
    p=Replay(n,x);r=Replay(n,x2)
    def diff(u,v):return (u[:,:-8]-v[:,:-8]).abs()
    d=diff(p.true,r.true)
    print('replay prefix max, mean, >1e-4 positions',d.max().item(),d.mean().item(),(d.amax(-1)>1e-4).sum().item())
    print('source prefix',diff(fn(n,x),fn(n,x2)).max().item())
    print('layerwise entry',*[diff(p.snap[i][0],r.snap[i][0]).max().item() for i in range(10)])
    def joint():
        xx=torch.cat((x,x2))
        a,b=Replay(n,xx).true.chunk(2);e=diff(a,b).max()
        u,v=fn(n,xx).chunk(2);print('joint',e.item(),diff(u,v).max().item())
        assert e<1e-4 and diff(u,v).max()<1e-4
    joint()
    # Only change grouping in FFN. Preserve the same expert minibatch size,
    # input strides, and expert addition order in the two forward passes.
    src=textwrap.dedent(inspect.getsource(type(n.ffn).forward))
    src=src.replace('order = experts.argsort()', 'order = experts.argsort(stable=True)')
    src=src.replace('rows = inputs[offset:end]', 'rows = F.pad(inputs[offset:end],(0,0,0,flat.shape[0]-count))')
    src=src.replace('pieces.append((values *','pieces.append((values[:count] *')
    ctx=dict(torch=torch,F=F);exec(src,ctx)
    orig=n.ffn.forward
    try:
        n.ffn.forward=types.MethodType(ctx['forward'],n.ffn)
        a=Replay(n,x).true;b=Replay(n,x2).true
        print('fixed tiles',diff(a,b).max().item(),'change to reference',diff(a,p.true).max().item())
        assert diff(a,b).max()<1e-4
    finally:n.ffn.forward=orig
if __name__=='__main__':
    setup(122305)
    torch.cuda.set_per_process_memory_fraction(.44)
    n,f=load('base',61036)
    audit(n,f,data('pilot')[:,:-1])
