"""Post hoc public tail risk, with no new parameter search. Frozen predictions only."""
from match_stats import *
from pathlib import Path
import os

def audit(out):
    w=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'
    e,z,a,seeds,rels=get_match(WORK/'matchCombined')
    orig=pd.read_csv(w/'qa3-trials.csv').query("fraction==0.75 & strict==0.80 & w==3")
    assert len(orig)==64
    # An average that is better on all checkpoints can mask a few bad examples.
    p=z['public']
    assert p.shape==(8,8,9,66)
    change=p-p[:,:,:1]
    inc=change.mean(-1)
    spikes=(change>.1).sum(-1)
    loss=z['nll'].mean((3,4,5))
    beh=z['strict'].mean((-1,-2))
    tail=(loss<=loss[:,:,:1]-.75*e['primary']) & (beh.mean(-1)>=.8-1e-8) & (beh.min(-1)>=.7-1e-8)
    assert np.array_equal(tail[:,3],tail[:,7])
    guarded=tail & (np.maximum.accumulate(inc,axis=2)<=.01)
    totals=[];diag=[]
    for j,tag in enumerate(a):
        wanted=[]
        for i,s in enumerate(seeds):
            begin,end=first(guarded[i,j],3)
            k=end//20
            top=int(max(spikes[i,j,:k+1])) if end>=0 else -1
            want=(top>=0 and top<=3)
            u=orig.query("tag==@tag & seed==@s").iloc[0]
            assert want==u.passed and (not want or end==int(u.confirm))
            limit=k+1 if end>=0 else 9
            highest=int(np.argmax(spikes[i,j,:limit]))
            diag.append(dict(tag=tag,seed=s,question_only=first(tail[i,j],3)[1],plus_mean=end,
                            needed=top,share=top/66 if top>=0 else None,pass_original=want,
                            peak_step=20*highest,worst_all_path=max(spikes[i,j]),
                            max_mean_delta=max(inc[i,j,:limit]),unique_hurt=int((change[i,j,:limit]>.1).any(0).sum())))
            wanted.append(top)
        for q in range(67):
            totals.append(dict(tag=tag,allowed=q,share=q/66,passed=sum(int(0<=v<=q) for v in wanted),n=len(seeds)))
    fact=[]
    d=(z['nll'][:,0,-1]-z['nll'][:,3,-1])
    diff=d.mean()
    for k,name in enumerate(rels):
        score=d[:,k]
        fact.append(dict(relation=name,shared=z['nll'][:,0,-1,k].mean(),full=z['nll'][:,3,-1,k].mean(),
                        absolute=score.mean(),contribution=score.mean()/4,fraction=score.mean()/(4*diff),
                        strict_shared=beh[:,0,-1,k].mean(),strict_full=beh[:,3,-1,k].mean()))
    assert abs(sum(r['contribution'] for r in fact)-diff)<1.e-6
    out.mkdir()
    for key,rows in [('public-limit',totals),('public-seeds',diag),('relation-gain',fact)]:
        df=pd.DataFrame(rows)
        txt=df.to_csv(index=False)
        (out/(key+'.csv')).write_text(txt)
        (w/('qa3-'+key+'.csv')).write_text(txt)
    dump(out/'audit.json',dict(source=sha(Path(__file__)),primary=e['primary'],recomputed=64))
if __name__=='__main__':audit(WORK/'servingLimits')

