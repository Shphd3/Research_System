from textdata import *
import json
a=old('base');data=np.load(O/'policy_base.npz')
g=a['B']-a['A'];test=data['test']
cases=[]
for j in np.flatnonzero(test & (docdom!='math')):
    for p in range(16):
        r=rows[j];s=p+129
        t=decode(r[s])
        if not t.strip().isalpha() or len(t.strip())<4 or r[s] not in r[:s] or not t.startswith(' '):continue
        prev=np.where(r[:s]==r[s])[0][-1]
        repeated=bool(((r[:s-1]==r[s-1]) & (r[1:s]==r[s])).any())
        pr=tok.decode(r[max(0,prev-5):prev+1].tolist())
        ctx=tok.decode(r[s-10:s].tolist())
        cases.append(dict(j=int(j),p=p,d=docdom[j],target=t,history=pr,context=ctx,pair=repeated,G=g[j,p],
           A=np.exp(-a['A'][j,p]),B=np.exp(-a['B'][j,p]),topA=decode(a['top_A'][j,p]),topB=decode(a['top_B'][j,p]),
           score=float(data['score'][j,p]),read=int(data['chosen'][j,p])))
(O/'examples_all.json').write_text(json.dumps(cases,ensure_ascii=False))
for typ in [0,1,2]:
 selected=[c for c in cases if c['A']>.04 and c['B']>.01 and c['pair']==(typ==1) and c['read']==(typ==0) and c['d']!='wiki']
 for c in sorted(selected,key=lambda a:[-a['G'],a['G'],abs(a['G'])][typ])[:6]:
    print(c['j'],c['p'],c['history'],' | ',c['context'],' >>',c['target'],round(c['A'],4),round(c['B'],4),round(c['score'],3))
