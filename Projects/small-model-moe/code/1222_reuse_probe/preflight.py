from common import *
setup()
x,b=inputs()
with torch.no_grad():
 for arm in src:
  n=net_for(arm,6000)
  check(n,x[:2,:384])
  for m in [4,12,12]:
   t=time.time()
   a=forward(n,x[:m]);torch.cuda.synchronize()
   print(m,a.shape,time.time()-t,mem(),flush=True)
  del n
