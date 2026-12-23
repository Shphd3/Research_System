from select_grid import rank, out
import itertools
with (out/'grid2').open('x') as f:
    for (o,p),rows in rank('dev','grid').items():
        _,_,q,v,_=rows[0]
        for i,(a,b) in enumerate(itertools.product([.25,.5,1,2,4],repeat=2)):
            print(f'{o}_{p}_{i}',o,0,p,q*a,v*b,file=f)
with (out/'tied').open('x') as f:
    for p in [0,1]:
        for i in range(25):
            lr=2**(i*.5-3)/9**p
            print(f't_{p}_{i}',0,0,p,lr,lr,file=f)
