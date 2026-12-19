import torch
from study import Study
from utility_select import direction

def test_utility_sign():
    torch.manual_seed(221)
    m=Study('study_select_4_24_gridpast1',dim=32,heads=4,rank=16,span=15,vocab=78,layers=2)
    x=torch.randint(0,12,(3,15));y=x.roll(-1,1)
    if torch.cuda.is_available():
        m=m.cuda()
        x=x.cuda();y=y.cuda()
    with torch.no_grad():u,g=direction(m,x,y)
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        _,(lp,gate,pointer),info=m.traces(x)
    y0=torch.zeros_like(u,requires_grad=True)
    # Add a small displacement to the exact frozen vocabulary logits.
    effect=(y0*info['r'].repeat_interleave(6,-1)) @ m.study_u.detach().T
    log=m.target(((lp+effect).log_softmax(-1),gate,pointer),x,y)
    derivative=torch.autograd.grad(log.sum(),y0)[0]
    torch.testing.assert_close(derivative,g,atol=2e-5,rtol=1.e-4)

