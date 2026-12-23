"""Paired estimates and conditional diagnostics. No model calls."""
from stats import weights,ci,write
import numpy as np, json,sys
from pathlib import Path
o,r,j=map(Path,sys.argv[1:4])
qs=json.loads((o/'questions.json').read_text())
y,grp,ph,cats,q=[np.array([a[k] for a in qs]) for k in ['correct','g','phrase','cats','q']]
i=np.arange(len(y))
assert np.array_equal(grp,i//64)
assert np.array_equal(cats[i,q],y//2)
ask=[];depth=[];nat=[];check=[];details=[];diff=[]
weights16=weights(16);weights32=weights(32)
def groups(x,mask):
    a=x[mask];g=grp[mask]
    assert np.all(np.unique(g,return_counts=True)[1]==len(a)//len(np.unique(g)))
    return a.reshape(len(np.unique(g)),-1).mean(1)
def audit(case,dm,z):
    ref=np.load(o/(f'ask_{case}.npz' if dm=='ask' else f'raw_test_{dm}_{case}.npz'))
    for k in (['A','B','wrongQ'] if dm=='ask' else ['A','B']):
        d=abs(z[k]-ref['q8' if k=='wrongQ' else k][:len(z[k])])
        assert d.mean()<.001
        check.append(dict(case=case,panel=dm,key=k,mae=d.mean(),max=d.max()))
for case in sys.argv[4:]:
    raw=np.load(r/f'{case}_ask.npz')
    audit(case,'ask',raw)
    z={k:raw[k].astype(float) for k in raw.files if raw[k].ndim==3}
    keys=list(z)
    for lex in [0,1]:
        vals={}
        for k in keys:
            a=z[k][:,lex]
            t=a[i,y]-a[i,y^1]
            u=a[i^1,y]-a[i^1,y^1]
            same=a[i,y]; rival=a[i,y^1]
            c=a[i[:,None],np.stack([y,y^1,y[i^1],y[i^1]^1],1)]
            win=(c[:,0]>c[:,1:].max(1))
            vals[k]={'I':t-u,'T':t,'U':u,'four':1.*win,'dual':1.*(win&win[i^1]),'binary':1.*(same>rival)}
        comps=[('A',k) for k in keys if k!='A']+[('phrase','other'),('rand','other'),('B','Q'),('gate_old','att'),('no_mid','no_early')]
        for a,b in comps:
            vals[a+'-'+b]={k:v-vals[b][k] for k,v in vals[a].items()}
        vals['interaction']={k:v-(vals['att'][k]-vals['gate_old'][k]) for k,v in vals['A-B'].items()}
        for style,sel in [('all',i>=0),('matched',ph==0),('alternative',ph==1)]:
            for k,v in vals.items():
                ask+=ci({m:groups(a,sel) for m,a in v.items()},weights32,case=case,lex=lex,wording=style,path=k,n=sel.sum(),groups=32)
            for c,d in [(0,3),(1,2)]:
                for k in ['no_mid-no_early','A-Q','A-no_early','A-no_mid','phrase-other']:
                    a=vals[k]['I']
                    v=groups(a,sel&(y//2==c));w=groups(a,sel&(y//2==d))
                    depth+=ci({'first':v,'second':w,'first_minus_second':v-w},weights16,case=case,lex=lex,wording=style,path=k,n=2*(sel&(y//2==c)).sum(),groups=16,objects='people-vehicles' if c==0 else 'craft-art')
        if lex==0:
            for k in ['A','Q','other','phrase','att','ffn','gate']:
                for l in range(2):
                    details.append(dict(case=case,path=k,row=l,prompt=qs[l]['text'],correct=int(y[l]),**{m:float(a[l]) for m,a in vals[k].items()}))
            for k in raw.files:
                if raw[k].ndim==2:
                    diff+=ci({k:groups(raw[k][:,0],i>=0)},weights32,case=case)
    blocks=[]
    for dm in ['web','news']:
        z=np.load(r/f'{case}_{dm}.npz')
        audit(case,dm,z)
        v={k:z[k].astype(float).mean(1) for k in z.files if k in keys}
        per={k:v[k]-v['A'] for k in v}
        per['A_absolute']=v['A']
        per['Q_over_gate_loss']=v['att']-v['gate']
        per['joint_minus_parts']=v['both']-v['att']-v['ffn']+v['A']
        per['gate_interaction']=(v['B']-v['A'])-(v['gate_old']-v['att'])
        blocks.append(per)
        nat+=ci(per,weights(256),case=case,domain=dm,articles=256,targets=4096)
    cols={k:np.r_[blocks[0][k],blocks[1][k]] for k in blocks[0]}
    wt=np.column_stack([weights(256),weights(256,seed=121802)])/2
    nat+=ci(cols,wt,case=case,domain='mixed',articles=512,targets=8192)
for name,rows in [('question',ask),('depth',depth),('natural',nat),('audit',check),('example',details),('scale',diff)]:
    write(j/f'{name}.csv',rows)
