"""Run the base arm of an agreed comparison while the second snapshot is being written."""
from common import *
import panels,gradients,mass,split
if __name__=='__main__':
 step=15259;arm='base'
 setup();data,b=inputs();n=net_for(arm,step)
 blocks=np.random.default_rng(122223).choice(np.arange(2048,4096),24*8,False).reshape(24,2,4)
 assert len(np.unique(data[blocks.flatten(),:512].cpu().numpy(),axis=0))==192
 check(n,data[:2,:384])
 panels.run(n,arm,step,data,b,16)
 mass.collect(arm,n,data,b,step)
 if not (O/f'{arm}{step}_direction.csv').exists():gradients.analyze(n,data,b,step,arm,blocks,24,O)
 split.decompose(n,data,b,step,arm,blocks)
