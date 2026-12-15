"""Recount paired transitions directly from prompt text, labels and raw shards.
Do not import analysis code. Validate signs, example, masks, and bootstrap samples."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
root=Path(sys.argv[1])
stat=root/'results'
summary={(x['style'],x['layer'],x['read'],x['metric']):float(x['mean']) for x in csv.DictReader(open(stat/'results.csv'))}
texts={}
for x in map(json.loads,(root/'inputs/stories.jsonl').read_text().splitlines()):
    texts[x['family'],int(x['style']=='use'),x['query'],x['flip']]=x
allrows={}; native={}; marks=[]; report={};mask_seen={}
for phase in ['smoke','full']:
    receipt=json.load(open(root/phase/'receipt.json'))
    assert receipt['complete']
    for part in receipt['shards']:
        path=root/phase/part['name']
        assert part['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as arr:
            bits=arr['change_bits']
            assert not bits[:,:,0,0].any() and (bits[:,:,1,0]>0).all()
            assert not bits[:,:,4:7,:,:9].any() and not bits[:,:,4:7,:,27:].any()
            for i,(key,z,base,ids) in enumerate(zip(arr['keys'],arr['scores'],arr['native'],arr['ids'])):
                ky=tuple(key)
                assert ky not in allrows and texts[ky]['ids']==ids.tolist()
                allrows[ky]=z.astype(float)
                native[ky]=base.astype(float)
                target=key[2]%2
                for branch,j in ((1,target),(2,1-target)):
                    vec=bits[i,:,0,branch,:]>0
                    expected=set(range(j*9,(j+1)*9))|set(range(j*9+18,j*9+27))
                    for l,a in zip(receipt['layers'],vec):
                        used=tuple(map(int,np.flatnonzero(a)))
                        assert set(used)<=expected
                        mask_seen.setdefault(f'{l}/{j}',set()).add(used)
assert set(allrows)==set(texts)
def col(ky):
    x=texts[ky]
    return x['cids'].index(x['ids'][x['positions'][ky[2]]])
def ok(ky,v):
    return int(v[5])==texts[ky]['cids'][col(ky)] and v[6]>0
def baseok(k):return ok(k,native[k])
def match(k):
    f,s,q,a=k
    return next((f,s,q,b) for b in range(4) if col((f,s,q,b))!=col(k) and col((f,s,q^1,b))==col((f,s,q^1,a)))
rows=[]
for style,st in enumerate(['name','use']):
    keys=sorted(k for k in texts if k[0]>=0 and k[1]==style)
    pairs=[(k,match(k)) for k in keys if k<match(k)]
    assert len(pairs)==1024
    for i,l in enumerate([3,13,23]):
        for j,b in enumerate(['P','S','X4','X5']):
            def vec(k,r=0):
                return native[k] if j==0 and r==0 else allrows[k][i,j,r]
            counts=np.zeros((2,2),int)
            delta=[]; shift=[]; related=[];eff=[]
            for k,t in pairs:
                before=int(baseok(k) and baseok(t)); after=int(ok(k,vec(k)) and ok(t,vec(t)))
                counts[before,after]+=1
                if j==1:
                    rows.append([st,l,k[0],k[2],k[3],t[3],before,after])
                for a,d in [(k,t),(t,k)]:
                    y,o=col(a),col(d)
                    def margin(v):return v[y]-v[o]
                    delta.append(vec(a)[4]-native[a][4])
                    shift.append(margin(native[a])-margin(vec(a)))
                    related.append(margin(vec(a))-margin(vec(a,1)))
                    eff.append(margin(vec(a,2))-margin(vec(a,1)))
            for key,value in [('dCE',np.mean(delta)),('drop',np.mean(shift)),('F',np.mean(eff)),('dr',np.mean(related)),('loss',counts[1,0]/counts[1].sum()),('paired',counts[:,1].sum()/1024)]:
                assert abs(summary[st,str(l),b,key]-value)<1e-9,(l,b,key,value)
            report[f'{st}/{l}/{b}']=counts.tolist()
with open(stat/'transitions.csv','w') as f:
    w=csv.writer(f);w.writerow(['style','layer','family','query','version1','version2','both_before','both_after']);w.writerows(rows)
# First lost case at L23 that survives L13. Descriptive only.
for key in sorted(k for k in texts if k[0]>=0 and k[1]==0):
    t=match(key)
    if baseok(key) and baseok(t) and not ok(key,allrows[key][2,1,0]) and all(ok(k,allrows[k][1,1,0]) for k in (key,t)):
        example=key;break
def record(ky):
    x=texts[ky];o=col(match(ky));y=col(ky)
    fixture=dict(x,correct=x['colors'][y],alternative=x['colors'][o])
    def details(v):
        top=int(v[5])
        return dict(margin=v[y]-v[o],ce=v[4],top=x['colors'][x['cids'].index(top)] if top in x['cids'] else str(top),
                    probability=float(np.exp(-v[4])))
    fixture['baseline']=details(native[ky])
    fixture['observations']={str(l):{b:[details(native[ky] if j==0 and r==0 else allrows[ky][i,j,r]) for r in range(3)]
                                    for j,b in enumerate(['P','S','X4','X5'])} for i,l in enumerate([3,13,23])}
    return fixture
cases={'fixed':record((-1,0,0,0)),'lost':record(example),'mate':record(match(example))}
(stat/'examples.json').write_text(json.dumps(cases,indent=2))
(stat/'verification.json').write_text(json.dumps(dict(transitions=report,masks={k:sorted(v) for k,v in mask_seen.items()},
                        tuples=len(allrows),independent_check=True),indent=2))
print({k:v for k,v in report.items() if k.endswith('/S')})
print(cases['lost']['text'],cases['lost']['baseline'],cases['lost']['observations']['23']['S'][0])
print('Mask patterns',[(k,len(v),tuple(len(u) for u in v)) for k,v in mask_seen.items()])
