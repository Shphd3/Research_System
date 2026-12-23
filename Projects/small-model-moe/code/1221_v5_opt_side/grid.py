import os, math, itertools
from pathlib import Path
out=Path(os.environ['OUT'])
base=sum(1/i for i in range(1,91))*.5
with (out/'grid').open('x') as f:
    for o,(Q,V) in enumerate([([5,20,80,320,1280],[1,4,16,64]),
                               ([.001,.004,.016,.064,.256],[.001,.004,.016,.064]),
                               ([.004,.016,.064,.256,1.024],[.001,.004,.016,.064])]):
        for p in [0,.5,1]:
            for i,(q,v) in enumerate(itertools.product(Q,V)):
                print(f'{o}_{p}_{i}',o,0,p,q/9**p,v/9**p,file=f)
    print("ref 0 0 1", base,base,file=f)
    print("groups 0 0 0", base,base,file=f)
