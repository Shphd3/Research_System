"""Post hoc check for temporary rather than permanent loss of public quality."""
from word_stats import first,js,sha,WORK,dump
import pandas as pd,numpy as np
import os
from pathlib import Path
p=WORK/'wordMatch1';dest=WORK/'word_timing';dest.mkdir()
w=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'
profiles=js(p/'done.json')['spec']
long=[];paired=[];time=[]
for k in range(17321,17329):
    source=p/str(k)/'scores.npz'
    assert sha(source)==js(source.parent/'conditions.json')['scores']
    z=np.load(source)['history']
    starts={}
    for j,(label,block,*rest) in enumerate(profiles):
        u=z[:,j]
        tail=u[:,1:,0].max(1)
        a=u[:,0,0];b=u[:,0,1]
        t=first(tail<=.01,100);assert t>=0
        s=t+99;starts[label,block]=t
        ok=(a-a[0]<=.005)&(b>=b[0]-.01)
        bad=np.flatnonzero(~ok[:s+1])
        long.append(dict(profile=label,tag=block,seed=k,start=t,confirm=s,continuous=ok[:s+1].all(),window=ok[t:s+1].all(),endpoint=ok[s],only_position=b[:s+1].min()>=b[0]-.01,
            start_loss=a[0],highest=a[:s+1].max(),peak_index=np.argmax(a[:s+1]),above=int(len(bad)),
            first_bad=int(bad.min()) if len(bad) else -1,last_bad=int(bad.max()) if len(bad) else -1,confirm_loss=a[s],last=a[-1],min_hit=b.min()))
        if (label,block) in [('read','shared'),('read','QK'),('low','shared')]:
            for h in range(101):
                time.append(dict(profile=label,tag=block,seed=k,step=h,loss=a[h],change=a[h]-a[0]))
    a=starts['low','shared'];b=starts['read','QK']
    paired.append(dict(seed=k,shared10=a,split20=b,start_ratio=a/b,confirm_ratio=(a+99)/(b+99)))
for nm,z in [('timing',long),('paired',paired),('first100',time)]:
    df=pd.DataFrame(z);df.to_csv(dest/(nm+'.csv'),index=False)
    df.to_csv(w/f'roster-dose-{nm}.csv',index=False,float_format='%.10g')
u=pd.DataFrame(long).groupby(['profile','tag']).agg(dict(continuous='sum',window='sum',endpoint='sum',only_position='sum',peak_index='median',above='median',last_bad='max',confirm_loss='mean',last='mean'))
u.to_csv(dest/'summary.csv');print(u.round(5).to_string())
dump(dest/'verified.json',dict(src=sha(Path(__file__)),form='post hoc',n=8))
