"""Zero attention scores or zero attention writes, one round at a time."""
from reduce import *
net,ref,h=getmodel(4)
zero=torch.zeros_like(net.layer.w_q.weight)
cs=[(t,b,'0','cut')for t in range(1,5)for b in 'QV']
out=[]
for p in range(2):
    idx,pos=panel(p)
    data=TokenSequences(str(OLD/'input/bins'),'heldout',CONTEXT).get(idx.tolist())
    loss,acc=measure(net,data,pos,4,{(b,'0'):zero for b in 'QV'},cs)
    assert np.array_equal(loss[0],np.load(RUN/f'r4_p{p}_grid.npz')['loss'][0])
    np.savez(RUN/f'extreme{p}.npz',loss=loss,acc=acc)
    e=Evaluation(OLD,idx,pos);d=loss[1:]-loss[0];v,inf=e.estimate(d)
    for i,(t,b,_,_) in enumerate(cs):
        arr=d[i].mean(1,dtype=float);w=1.96*arr.std(ddof=1)/8
        out.append(dict(panel=p,loop=t,zero=b,all=arr.mean(),lo=arr.mean()-w,hi=arr.mean()+w,low=v[i,2],high=v[i,0],lost=(acc[0]>acc[i+1]).mean(),gained=(acc[0]<acc[i+1]).mean()))
save('extreme',out)
