import os,csv
from pathlib import Path
from collections import defaultdict
from statistics import median
out=Path(os.environ['OUT'])
def rank(dev,grid):
    config={l.split()[0]:l.split()[1:] for l in (out/grid).read_text().splitlines()}
    tt=defaultdict(list)
    for path in sorted((out/dev).glob('*.csv')):
        for r in csv.DictReader(path.open()):
            tt[r['id']].append(int(r['T']) or 10**9)
    groups=defaultdict(list)
    for k in config:
        o,pre,p,q,v=config[k]
        t=tt[k]
        groups[(o,p)].append(((t.count(10**9),median(t),sum(t)),k,float(q),float(v),t))
    return {k:sorted(v) for k,v in groups.items()}
if __name__=='__main__':
    import sys
    for k,l in rank(*sys.argv[1:]).items():print(k,*l[:2])
