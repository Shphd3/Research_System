"""Cluster-paired intervals. Fixed-panel feature support follows the prior rank analysis."""
import csv
from measure import OUT, np, json, Path, sha, panel, OLD
from loop import Evaluation
from scipy.stats import t

REPORT=Path(__file__).resolve().parents[4]/'daily_research_reports/1216/loop_literature'
def interval(y,inf,tag,row):
    n=len(inf)
    width=t.ppf(.975,n-1)*np.linalg.norm(inf)*np.sqrt(n/(n-1))
    row.update({tag:y,tag+'_lo':y-width,tag+'_hi':y+width})
def paired(x,mask):
    mean=x[mask].mean()
    return mean,((x-mean)*mask).sum(1)/mask.sum()
def output(name,rows):
    with (REPORT/name).open('w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)

rows=[];audit=[]
for alt in (0,1):
    ig='AB'[alt]
    primary=OUT/f'panel{alt}.npz'
    extra=OUT/f'verify{alt}.npz'
    online=OUT/f'online{alt}.npz'
    assert sha(online)==json.loads((OUT/'online.json').read_text())['panels'][alt]['sha']
    raw=np.load(primary)
    assert sha(primary)==json.loads((OUT/'full.json').read_text())['panels'][alt]['sha']
    assert sha(extra)==json.loads((OUT/'verify.json').read_text())['panels'][alt]['sha']
    e=Evaluation(OLD,*panel(alt))
    length=raw['nvis']
    for source,f in [('main',raw),('check',np.load(extra)),('online',np.load(online))]:
        X={k:f[k].astype(float) for k in f if k not in ['idx','pos','nvis','reference']}
        for k in ('rand','selfrand'):
            if k+'0' in X:
                for pref in ('','mass_'):
                    X[pref+k]=np.mean([X[pref+k+str(r)] for r in range(4)],0)
        keys=['444','344','434','443','433','v1','v16','v64','rand','top3','top4','kv16','kv64']
        pairs=[('443','434'),('344','443'),('rand','v16'),('rand','top3'),('v16','top3'),('top3','top4'),('v64','top3')]
        if source=='main':
            keys+=['333','334','343','v4','kv1','kv4','earliest','selfrand','noop']
            pairs+=[('selfrand','v16'),('v1','v16'),('kv16','v16')]
        elif source=='check':
            keys+=['popular','lag','top3_kv','top3_oldk']
            pairs+=[('popular','top3'),('lag','top3'),('top3_oldk','top3'),('top3','top3_kv'),('top3_oldk','top3_kv')]
        else:
            keys=['444']+[f'{p}{method}{w}' for p in ('','v_') for w in [16,64] for method in ('cum','instant','fifo')]
            pairs=[(f'{p}{method}{w}',f'{p}instant{w}') for p in ('','v_') for w in [16,64] for method in ('cum','fifo')]
            pairs += [('cum16','fifo16'),('instant16','v_instant16'),('instant16','top3_kv')]
            X['top3_kv']=np.load(extra)['top3_kv'].astype(float)
        effects={k:X[k]-X['444'] for k in keys}
        for a,b in pairs: effects[a+'-'+b]=X[a]-X[b]
        if source=='main':effects['QxV']=X['343']-X['344']-X['443']+X['444']
        val=np.stack(list(effects.values()))
        v,inf=e.estimate(val)
        c,adj=e.estimate(val,True)
        for j,(k,x) in enumerate(effects.items()):
            row=dict(panel=ig,source=source,condition=k,n=x.size,baseline=X['444'].mean(),n128=int((length>=128).sum()))
            interval(*paired(x,length>0),'all',row)
            interval(*paired(x,length>=128),'long128',row)
            for b,name in [(0,'high'),(1,'mid'),(2,'low')]:interval(v[j,b],inf[j,:,b],name,row)
            interval(v[j,2]-v[j,0],inf[j,:,2]-inf[j,:,0],'low_high',row)
            interval(c[j,2]-c[j,0],adj[j,:,2]-adj[j,:,0],'same_id_gap',row)
            row['mass4']=X['mass_'+k].mean() if 'mass_'+k in X else ''
            row['same_set_fraction']=X['overlap_'+k].mean() if 'overlap_'+k in X else ''
            row['top3_recall']=X['hit_'+k].mean() if 'hit_'+k in X else ''
            rows.append(row)
            if (source=='main' and k in ['344','434','443','433','v1','v16','v64','rand','top3','top4','443-434','344-443','rand-v16','v16-top3','QxV','selfrand-v16']) or (source=='check' and k in ['popular','lag','top3_kv','top3_oldk','popular-top3','lag-top3','top3-top3_kv']):
                vals=' '.join('%+.6f'%row[j] for j in ['all','all_lo','all_hi','long128','high','low','same_id_gap','same_id_gap_lo','same_id_gap_hi'])
                print(ig,k,vals)
        if source=='check':
            entry=dict(panel=ig,eligible=length.size,all_sources=64*4096,ever_selected=int(X['distinct'].sum()),
                ever_selected_past=int(X['distinct_past'].sum()),selections=int(X['fresh_requests'].sum()),
                feature_support=e.metadata)
            for k in ['distinct','distinct_past']:
                y=X[k]/4096.
                interval(y.mean(),(y-y.mean())/len(y),k,entry)
            pk=np.load(online)['peak']
            entry.update(min_peak=int(pk.min()),max_peak=int(pk.max()),mean_peak=float(pk.mean()))
            audit.append(entry)
output('results.csv',rows)
(REPORT/'coverage.json').write_text(json.dumps(audit,indent=2))
