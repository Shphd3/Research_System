"""Matched bootstrap by clue set and by article within corpus."""
from stats import weights,ci,write
import numpy as np,json,sys
from pathlib import Path
o,r,j=map(Path,sys.argv[1:4])
panel=json.loads((o/'questions.json').read_text())
y,grp,ph=[np.array([d[k] for d in panel]) for k in ['correct','g','phrase']]
a=np.arange(len(y));w32=weights(32);w16=weights(16)
nat=[];swap=[];depth=[];checks=[]
for case in sys.argv[4:]:
    raw=np.load(r/f'check_{case}_ask.npz')
    orig=np.load(r/f'{case}_ask.npz')
    checks.append(dict(case=case,kind='ask',self_mae=np.abs(raw['A']-raw['self']).mean(),
                       ref_mae=np.abs(raw['A']-orig['A']).mean(),swap_mae=np.abs(raw['other_joint']-orig['wrongQ']).mean()))
    for lex in [0,1]:
        I={};win={}
        for k,mat in raw.items():
            v=mat[:,lex].astype('float64')
            g=v[:,::2]-v[:,1::2]
            I[k]=(g[a,y//2]-g[a^1,y//2])*(1-2*(y%2))
            win[k]=(v[a,y]>np.maximum.reduce([v[a,y^1],v[a,y[a^1]],v[a,y[a^1]^1]])).astype(float)
        for metric,M in [('I',I),('four',win)]:
            d={k:M['A']-v for k,v in M.items()}
            d['x_minus_mix']=d['other_x']-d['other_mix']
            d['x_minus_phrase']=d['other_x']-d['phrase_x']
            d['x_minus_rand']=d['other_x']-d['rand_x']
            d['mix_minus_phrase']=d['other_mix']-d['phrase_mix']
            d['mix_minus_rand']=d['other_mix']-d['rand_mix']
            for name,mask in [('all',a>=0),('matched',ph==0),('alternative',ph==1)]:
                swap+=ci({k:v[mask].reshape(32,-1).mean(1) for k,v in d.items()},w32,case=case,lex=lex,n=mask.sum(),wording=name,metric=metric)
                for pre in ['','zero_']:
                    for early in ['early','short']:
                        v=d[pre+early]-d[pre+'mid']
                        vals=[v[mask&(y//2==c)].reshape(16,-1).mean(1) for c in (0,3)]
                        depth+=ci({'people':vals[0],'vehicles':vals[1],'interaction':vals[0]-vals[1]},w16,case=case,lex=lex,wording=name,metric=metric,level=pre+early)
    blocks=[]
    for dom in ['web','news']:
        z=np.load(r/f'check_{case}_{dom}.npz')
        orig=np.load(o/f'raw_test_{dom}_{case}.npz')
        checks.append(dict(case=case,kind=dom,self_mae=np.abs(z['A']-z['self']).mean(),ref_mae=np.abs(z['A']-orig['A'][256:768]).mean()))
        vals={k:v.astype(float).mean(1) for k,v in z.items()}
        per={k:v-vals['A'] for k,v in vals.items() if k!='changed'}
        per['changed']=vals['changed']
        per['ffn_minus_att']=per['ffn']-per['att']
        per['inputs_minus_route']=per['inputs']-per['route']
        per['route_x_inputs']=per['both_fixed_shgate']-per['inputs']-per['route']
        per['early_minus_mid']=per['ffn_noearly']-per['ffn_nomid']
        blocks.append(per)
        nat+=ci(per,weights(512),case=case,domain=dom,articles=512,targets=8192)
    wt=np.column_stack([weights(512),weights(512,seed=121802)])/2
    nat+=ci({k:np.r_[blocks[0][k],blocks[1][k]] for k in blocks[0]},wt,case=case,domain='mixed',articles=1024,targets=16384)
for k,v in [('qswap',swap),('ffn',nat),('depth_check',depth),('replay',checks)]:
    write(j/f'{k}.csv',v)
