"""Direct paired contrast, target composition and within-ID term on the same panels."""
from measure import np,OUT,OLD,json,Path,sha,TokenSequences,CONTEXT,panel
from loop import Evaluation
from tokenizers import Tokenizer
import math
from scipy.stats import t
bins=OLD/'input/bins'
manifest=json.loads((bins/'manifest.json').read_text())
assert sha(Path(manifest['tokenizer_path']))==manifest['tokenizer_sha256']
tk=Tokenizer.from_file(manifest['tokenizer_path'])
freq=json.loads((bins/'target_frequency.json').read_text())
counts=np.asarray(freq['counts'])
buckets=np.load(bins/'target_groups.npy')
order=sorted([int(k) for k in np.where(counts>0)[0] if k!=50256],key=lambda i:(counts[i],i))
for n,group in enumerate(np.array_split(order,3)):assert np.all(buckets[group]==n)
out=[]
for alt in [0,1]:
    ix,pos=panel(alt)
    e=Evaluation(OLD,ix,pos)
    arr=np.load(OUT/f'online{alt}.npz')
    tok=TokenSequences(str(bins),'heldout',CONTEXT).get(ix.tolist()).numpy()
    y=e.targets
    assert np.array_equal(y,tok[np.arange(len(tok))[:,None],pos+1])
    d=arr['cum16'].astype(float)-arr['instant16']
    means=np.bincount(y.ravel(),weights=d.ravel())/np.bincount(y.ravel()).clip(min=1)
    high=e.position_weights[:,:,0]
    low=e.position_weights[:,:,2]
    w=low-high
    def gap(a):return float((w*a).sum())
    entry=dict(panel='AB'[alt],difference='cum16 - instant16',raw=gap(d),composition=gap(means[y]),
               within=gap(d-means[y]),groups=[],low_at_singletons=float(low[np.bincount(y.ravel())[y]==1].sum()))
    assert abs(entry['raw']-entry['composition']-entry['within'])<1e-10
    for k,name in enumerate(freq['group_order']):
        m=buckets[y]==k
        if not m.any():continue
        r=d[m].mean()
        u=((d-r)*m).sum(1)/m.sum()
        ci=t.ppf(.975,63)*np.sqrt(64/63)*np.linalg.norm(u)
        entry['groups'].append(dict(group=name,n=int(m.sum()),contrast=float(r),lo=float(r-ci),hi=float(r+ci),
             cum_mean=float((arr['cum16']-arr['444'])[m].mean(dtype=float)),instant_mean=float((arr['instant16']-arr['444'])[m].mean(dtype=float)),
             low_feature_weight=float(low[m].sum()),high_feature_weight=float(high[m].sum())))
    out.append(entry)
    print(entry)
    if alt==0:
        examples=[]
        for row,col in np.argwhere(abs(d)>.3):
            j=int(pos[row,col]);yy=int(y[row,col]);target=tk.decode([yy]).strip()
            if not target.isalpha() or len(target)<4 or j<42 or 50256 in tok[row,j-41:j+1]:continue
            where=np.where(tok[row,j-40:j-15]==yy)[0]
            if not len(where):continue
            examples.append(dict(ix=int(ix[row]),row=int(row),col=int(col),position=j,id=yy,word=target,
                          prefix=tk.decode(tok[row,j-31:j+1].tolist()),gap=float(d[row,col]),
                          prob={k:math.exp(-float(arr[k][row,col])) for k in ('444','cum16','instant16','fifo16')}))
        (OUT/'illustrations.json').write_text(json.dumps(examples,indent=1,ensure_ascii=False))
report=Path(__file__).resolve().parents[4]/'daily_research_reports/1216/loop_literature'
(report/'frequency.json').write_text(json.dumps(out,indent=2))
