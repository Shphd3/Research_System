from select_grid import rank, out
with (out/'locked').open('x') as f:
    for row in (out/'grid').read_text().splitlines()[-2:]: print(row,file=f)
    for (o,p),rows in rank('dev2','grid2').items():
        _,_,q,v,t=rows[0]
        print(f'{o}_p{p}',o,0,p,q,v,file=f)
        if p in ['0','1']: print(f'{o}_before{p}',o,1,0,q,v,file=f)
    for (o,p),rows in rank('devt','tied').items():
        _,_,q,v,t=rows[0]
        print(f't_p{p}',o,0,p,q,v,file=f)
