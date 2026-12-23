"""Independent review of contrasts used in the briefing. Needs only numpy and saved scores."""
import csv,json,sys
from pathlib import Path
import numpy as np
root,rec=map(Path,sys.argv[1:])
def report(name): return list(csv.DictReader((rec/name).open()))
def check(x,y): np.testing.assert_allclose(x,float(y),rtol=0,atol=1e-9)
for code in ('hrj','dclm'):
    tab={r['contrast']:r['mean'] for r in report(code+'_effects.csv')}
    data=[np.load(root/f'{code}{s}.npz') for s in range(1213,1216)]
    names=data[0]['names'].tolist()
    y=np.stack([z['nll'].astype('float64') for z in data]).mean((0,1,*range(3,1+data[0]['nll'].ndim)))
    losses=dict(zip(names,y))
    for name,n in losses.items():
        check(n-losses[name[:2]+'_native'],tab[name])
    print(code,'verified native contrasts',len(names))
for code,name in [('transfer','v6_effects'),('local','locality')]:
    for arm in ('full','latest'):
        z=np.load(root/f'{code}_{arm}.npz')
        assert z['nll'].shape[0]==256 and z['nll'].shape[-1]==16
        x=dict(zip(z['names'],z['nll'].mean((0,2),dtype=float)))
        for row in report(name+'.csv'):
            if row['arm']!=arm: continue
            k=row['contrast']
            if '-' in k:
                a,b=k.split('-')
                if '_' in a:b=a.split('_')[0]+'_'+b
            else:a,b=k,'native'
            check(x[a]-x[b],row['mean'])
        print(code,arm,'verified table')
    assert np.array_equal(np.load(root/f'{code}_full.npz')['rows'],np.load(root/f'{code}_latest.npz')['rows'])
answers=[json.loads(l) for l in open(root/'relations.jsonl')]
out=json.loads((rec/'b_results.json').read_text())
for arm in ('full','latest'):
    for sty in (0,1):
        v=np.load(root/f'b_{arm}_{sty}.npz')
        r=out[arm+str(sty)]
        questions=[row for row in answers if row['style']==sty and row['g']>=192]
        y=v['y'].astype(float)
        option=np.array([q['ans'] for q in questions])
        right=(y[:,0,1]>y[:,0,0])==option
        assert (y[:,0,1]!=y[:,0,0]).all()
        count=0
        for i,q in enumerate(questions):
            if q['k']==2 and q['a']==0 and right[i] and right[i^4]:count+=1
        check(count/1024,r['2']['both_a'][0])
        print(arm,sty,'correct after and before',count,'/1024')
        ix=np.arange(len(y))
        choice=np.logaddexp(y[:,:,0],y[:,:,1])-y[ix,:,option]
        for label,z in [('NLL',y[:,:,2]),('choice',choice),('mass',y[:,:,2]-choice)]:
            delta=(z[:,4]-z[:,0]).reshape(-1,2,16)
            value=delta[:,1].mean()-delta[:,0].mean()
            row=next(w for w in report('b_decompose.csv') if w['arm']==arm and int(w['prompt'])==sty and w['path']=='skip8' and w['component']==label)
            check(value,row['I'])
print('OK')
