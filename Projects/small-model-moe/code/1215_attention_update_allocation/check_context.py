"""N5+N6 native CPU qualification with artificial adapters. No evaluation selection."""
from attention_inputs import hide_unavailable_extensions
hide_unavailable_extensions()
from serve import *
from same_word import compare,match
from collapse import sparse
from split import delta
root=Path(os.environ['ROOT'])
out=root/'reviews'/'check_serve'
out.mkdir(exist_ok=True)
if __name__=='__main__':
    m=Model('o',device='cpu')
    ts,d=load_doc(root,'sae_dev',16,2260)
    ext,k=load_doc(root,'sae_dev',16,2290)
    # For the technical check only force one identical site so the path runs even in small samples.
    ext[:2,7]=279
    ts[0,7]=279
    batch=m.data(ts);val=m.data(ext)
    for b in ['v','o']:
        block=getattr(m.att,b+'_proj')
        torch.manual_seed(3678)
        W=block.weight
        z=torch.randn_like(W)*.001
        D=torch.randn((4,*W.shape))*.0002
        gate=torch.randn(4,W.shape[-1])/math.sqrt(W.shape[-1])
        par,info,x=calibrate(m,b,batch,W+z,D,gate)
        old=m.block;m.block=block
        with torch.no_grad():ref=torch.cat([m.loss(h,(z,D),gate)[0].double()for h in parts(val)])
        m.block=old
        compare(m,b,par,data_x(m,b,batch),ts,ext,k,val,ref,0,out)
        z=read(out/(b+'_swap.json'))
        print(b,z['count'],z['baseline_max'],z['prefix_max'],flush=True)
        for key,fn,n in methods(par,info,{'1':{'gain':1},'2':{'gain':1.125}},W):
            if key in ('all','full','top1','fit50','gap50','cal1','merge','dense'):
                r,_=serve(m,b,fn,val)
                if key in ('all','full'):assert (ref-r).abs().max()<.002
        setproj(m,b,block)
    for rank in range(4):
        x=torch.load(root/'large-r6'/f'stream{rank}'/'directions.pt',weights_only=True,map_location='cpu')
        assert 'dirs'in x and 'scales'in x
    print('CPU technical path OK')
