"""Extra update on hard observations. The posterior is used at training only."""
def parse(arm):
    _,kind,lam,sub=arm.split('_',3)
    assert kind in ('public','all')
    return kind,int(lam)/100.,sub

def components(model,x,y,kind):
    parts=model.predict(x)
    if kind=='all':
        loss=-model.target(parts,x,y)
        return loss,loss.square()/8.
    assert kind=='public'
    lp,post,by=model.target(parts,x,y,details=True)
    public=parts[0].gather(-1,y[...,None]).squeeze(-1)
    return -lp,post[...,0].detach()*public.square()/8.
