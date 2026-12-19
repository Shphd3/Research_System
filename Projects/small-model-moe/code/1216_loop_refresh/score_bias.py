"""Match the mean low-bucket probability on A/B using a common score offset. No labels in fitting."""
from measure import OUT,sha,Path,np,json
from scipy.stats import t
from scipy.optimize import brentq
import csv
REPORT=Path(__file__).resolve().parents[4]/'daily_research_reports/1216/loop_literature'
def load(i):
    src=OUT/f'bias{(0,7,5,11)[i]}.npz'
    assert sha(src)==json.loads((OUT/'bias.json').read_text())['panels'][i]['sha']
    return dict(np.load(src))
def cat(a,b):
    return {k:np.vstack([a[k],b[k]]) for k in a}
def partition(lp,b):
    return np.log1p(np.exp(lp)*np.expm1(b))
def moved(lp,b):return lp+b-partition(lp,b)
train=cat(load(0),load(1))
lp=train['instant16_lp'].astype(float)
target=np.exp(train['cum16_lp'].astype(float)).mean()
b=brentq(lambda v:np.exp(moved(lp,v)).mean()-target,-10,10)
assert abs(np.exp(moved(lp,b)).mean()-target)<1e-10
print('A/B',np.exp(lp).mean(),target,'offset',b)
c,d=load(2),load(3)
rows=[]
for panel,a in [('C',c),('D',d),('CD',cat(c,d))]:
    n=len(a['is_low'])
    y=a['is_low']
    i=a['instant16_lp'].astype(float)
    lp={'I':i,'C':a['cum16_lp'].astype(float),'B':moved(i,b)}
    nll={'I':a['instant16'].astype(float),'C':a['cum16'].astype(float)}
    nll['B']=nll['I']+partition(i,b)-b*y
    np.testing.assert_allclose((nll['I']+lp['I'])[y],(nll['B']+lp['B'])[y],atol=1e-12)
    binary={k:np.where(y,-v,-np.log1p(-np.exp(v))) for k,v in lp.items()}
    freq={k:np.exp(v) for k,v in lp.items()}
    for group,m in [('all',np.ones_like(y)),('low',y),('other',~y)]:
        for metric,quant in [('nll',nll),('binary',binary),('mass',freq)]:
            row=dict(panel=panel,group=group,metric=metric,n=int(m.sum()),label_rate=y[m].mean(),offset=b,fit_initial=float(np.exp(train['instant16_lp'].astype(float)).mean()),fit_goal=target)
            for tag in ('I','C','B','C-I','B-I','B-C'):
                v=quant[tag] if len(tag)==1 else quant[tag[0]]-quant[tag[2]]
                mu=v[m].mean()
                u=((v-mu)*m).sum(1)/m.sum()
                w=t.ppf(.975,n-1)*np.linalg.norm(u)*np.sqrt(n/(n-1))
                row.update({tag:mu,tag+'_lo':mu-w,tag+'_hi':mu+w})
            if group=='low' and metric=='nll':row['ratio']=(row['B-I']/row['C-I'])
            else:row['ratio']=''
            rows.append(row)
            print(panel,group,metric, *(k+'='+str(np.round(row[k],7)) for k in ('I','C','B','C-I','B-I','B-C','B-C_lo','B-C_hi')),row['ratio'])
    print('observed low',y.mean())
with (REPORT/'bias.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
