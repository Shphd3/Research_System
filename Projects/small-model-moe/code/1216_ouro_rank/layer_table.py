"""Flat meeting table and matched contrasts, directly from the audited scan."""
from inputs import ROOT, RANKS
from reduce import table
from pathlib import Path
import numpy as np, json, sys

def make(folder,dest):
    d=json.loads((folder/'tables.json').read_text())
    kv={(x['loop'],x['layer'],x['block']):x for x in d['kv']}
    f={(x['loop'],x['layer'],x['block']):x for x in d['rows'] if x['panel']=='A' and x['tolerance']==.01}
    losses={(x['loop'],x['layer'],x['block']):x['delta'] for x in d['curves'] if x['panel']=='A' and x['rank']==1024}
    tab=[]
    for i in range(1,25):
        for t in range(1,5):
            row={'物理层':i,'轮次':t}
            for b in 'KV':
                s=kv[t,i,b]
                row[f'{b} 激活有效秩 A+B']=s['erank']
                row[f'{b} 与上轮平均余弦 A+B']=s['cosine']
                row[f'{b} 单层达标秩 A']=f[t,i,b]['stable']
                row[f'{b} 单层保留1024的增损 A']=losses[t,i,b]
            for b in 'QO':
                row[f'{b} 单层达标秩 A']=f[t,i,b]['stable']
            tab.append(row)
    assert len(tab)==96
    table(dest/'layers.csv',tab)
    for t in range(1,5):
        def values(b):return np.array([f[t,i,b]['stable'] for i in range(1,25)])
        print(t,'K < V, K = V, K > V',[(fn(values('K'),values('V'))).sum() for fn in [np.less,np.equal,np.greater]])
        for b in 'QKVO':
            r=values(b)
            print(t,b,'over half rank',sum(r>1024),'max',max(r),'at',list(np.flatnonzero(r==max(r))+1),'median',np.median(r))
    for b in 'QKVO':
        r=np.array([f[4,i,b]['stable']-f[1,i,b]['stable'] for i in range(1,25)])
        print('fourth vs first',b,'up',sum(r>0),'tie',sum(r==0),'down',sum(r<0))
    for b in 'KV':
        for t in [1,4]:
            print(b,t,'joint delta - sum individual at 1024',losses[t,0,b],sum(losses[t,i,b] for i in range(1,25)))
if __name__=='__main__':make(ROOT/sys.argv[1],Path(sys.argv[2]))
