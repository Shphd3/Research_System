from runner21 import *
init()
for a,s in [('base',61036),('full',3000),('nomix',61036),('unet2',61036)]:
    n,f=load(a,s)
    b=next(Tasks('real').batches())
    errors=[]
    def compare(layer,args,kwargs,y):
        u=layer.original21(*args,**kwargs)
        errors.append(((y-u).abs().max().item(),(y-u).abs().mean().item(),u.abs().max().item(),((y-u).norm()/u.norm()).item()))
    hook=n.ffn.register_forward_hook(compare,with_kwargs=True)
    h=f(n,b.x)
    hook.remove()
    assert len(errors)==10 and max(v[3] for v in errors)<3.e-6 and max(v[0]/max(v[2],1) for v in errors)<1.e-5,errors
    print(a,'expert errors',errors)
    validate(n,f,a,b,h)
    del n,f,h;gc.collect();torch.cuda.empty_cache()
