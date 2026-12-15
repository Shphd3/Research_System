"""Compare matched training worlds under word-order shifts, with the common warm-start qualification."""
import numpy as np,pandas as pd
from read_s2 import read,ROOT,boot
from read_fold_syn import save
q=ROOT/'syntax-c2'
assert (q/'DONE').exists()
a=[];p=[]
for i in range(15101,15113):
    stream=None
    for form in ('normal','moved','late'):
        loc=q/f'seed{i}'/form
        r=read(loc/'setting.json')
        if stream is None:stream=r['stream']
        assert stream==r['stream'] and sum(r['exposures'][j]for j in r['rare'])==1024
        a+=read(loc/'measure.json')
        p.append(pd.read_csv(loc/'intervention.csv'))
x=pd.DataFrame(a);y=pd.concat(p)
valid=x.groupby('seed').eligible.all()
x['ok']=x.seed.map(valid);y['ok']=y.seed.map(valid)
assert len(x)==108 and len(y)==2160 and not x.duplicated(['condition','seed','arm']).any()
print('warm start',valid.sum(),'/12',x[~x.eligible].drop_duplicates(['seed','condition'])[['seed','condition','init_hit']].to_string(index=False))
save(x,'syntax_arms');save(y,'syntax_effect')
rows=[];comp=[];summary=[];shifts=[]
for group,good in [('all',False),('eligible',True)]:
    xx=x[x.ok] if good else x
    yy=y[y.ok] if good else y
    for (form,k),t in xx.groupby(['condition','arm']):
        summary.append(dict(group=group,condition=form,arm=k,count=len(t),passes=int(t.confirm.notna().sum()),
                        **{j:t[j].mean()for j in ['mix_tail','end_tail','end_unseen','end_macro_acc','end_old','end_general']}))
    for form,t in xx.groupby('condition'):
        for var in ['mix_tail','end_tail','end_unseen','end_macro_acc','end_old','end_general']:
            for k in ['read','dense']:
                v=t.pivot(index='seed',columns='arm',values=var)
                comp.append(dict(group=group,condition=form,other=k,metric=var,**boot(v.value-v[k])))
    z=yy.query("arm=='value'and action=='town'and slot>=0")
    for (form,slot),t in z.groupby(['condition','slot']):
        winner=z[z.condition==form].groupby('seed')['tail'].idxmax()
        best=z[z.condition==form].pivot(index='seed',columns='slot',values='tail').idxmax(axis=1)
        rows.append(dict(group=group,condition=form,slot=slot,word=t.word.iloc[0],mass=t.mass.mean(),count_peak=int((best==slot).sum()),
                    rms=t.rms.mean(),old=t.old.mean(),**boot(t['tail'])))
    for form,i,j in [('normal',4,3),('moved',3,4),('late',7,8)]:
        v=z[z.condition==form].pivot(index='seed',columns='slot',values='tail')
        shifts.append(dict(group=group,condition=form,left=i,right=j,**boot(v[i]-v[j])))
for body,title in [(rows,'sites'),(comp,'paired'),(summary,'mean'),(shifts,'shifts')]:save(pd.DataFrame(body),'syntax_'+title)
print(pd.DataFrame(summary).query("group=='eligible'").round(4).to_string(index=False))
print(pd.DataFrame(rows).query("group=='eligible'").groupby('condition').apply(lambda d:d.nlargest(3,'delta'))[['slot','word','delta','lo','hi','mass','count_peak']].round(4).to_string())
