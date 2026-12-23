"""P3. Directional contrasts balanced by word-pair and question. Shapley across 24 orders."""
from analysis16 import *
from itertools import permutations
def partition(w,prefix='fact'):
    names='OPDT'
    s={t:0 for t in names}
    def get(ids):return w[prefix+(''.join(k for k in names if k in ids) or 'old')]
    for seq in permutations(names):
        for i,n in enumerate(seq):
            s[n]+=(get(seq[:i+1])-get(seq[:i]))/24.
    s['all']=get(names)-get([])
    assert np.abs(s['all']-sum(s[n] for n in names)).max()<1.e-6
    s['PvsD']=s['P']-s['D'];s['TvsP']=s['T']-s['P']
    for n in names:s['last'+n]=get(names)-get(names.replace(n,''))
    return s
def tm(w):
    r={k:w['A']-w[k] for k in ['tok_a','tok_f','tok_both','tok_route','tok_input','tok_gate','tok_null']}
    r['f_vs_a']=r['tok_f']-r['tok_a']
    r['input_vs_route']=r['tok_input']-r['tok_route']
    for k in ['tok_both','tok_f','tok_a']:
        r[k+'_recompute']=w[k]-w[k+'Old']
        r[k+'_minus_orig']=r[k+'_recompute']-(w['A']-w['B'])
    return r
def natural(case,split):
    with np.load(out/f'{case}_parts_{split}.npz') as f:w={k:-x.astype(float) for k,x in f.items() if k!='target'}
    n,L=w['A'].shape
    table=Table(case,split,n,n*L)
    for k,v in partition(w).items():table.add('part_'+k,v)
    for k,v in tm(w).items():table.add(k,v)
    for k,v in w.items():table.add('loss_'+k,w['A']-v)
    rows=table.finish()
    dump(f'{case}_parts_{split}.csv',rows)
    print(case,split, ' '.join(t['metric']+' %.6f'%t['est'] for t in rows if t['metric'] in ['part_O','part_P','part_D','part_T','part_all','tok_a','tok_f','tok_input','tok_route','tok_both_minus_orig']))
def contrasts(w):
    res={}
    for pre in ['','clamp']:
        a,b,c,d,e=[w[pre+k] for k in 'ABCDE']
        res.update({pre+k:v for k,v in dict(whole=a-e,read=a-b,readNoExpert=c-d,expert=a-c,expertOld=b-d,interaction=a-b-c+d,write=d-e).items()})
    for k in ['fact','ask']:
        res.update({k+'_'+a:b for a,b in partition(w,k).items()})
    res.update(tm(w))
    for path in ['q','d','eq','wr','nq','hq']:
        for t in ['7','8','9']:
            res[path+t+'_specific']=w[path+t+'phrase']-w[path+t+'other']
        res[path+'8minus7']=res[path+'8_specific']-res[path+'7_specific']
    for k in ['current','history','joint']:
        res[k+'swap']=w[k+'phrase']-w[k+'other']
    res['currentVsHistory']=res['currentswap']-res['historyswap']
    for k in ['att','renew','expert']:
        res['move'+k]=w['move'+k+'phrase']-w['move'+k+'opposite']
        res['move'+k+'vsRand']=w['move'+k+'random']-w['move'+k+'opposite']
    for k in ['7','8','9']:res['G'+k]=w['full'+k]-w['none'+k]
    res['G8minus7']=res['G8']-res['G7']
    for k in ['allPred','allDoc','allD16','omit789','omit7','omit8','omit9','none8','reuseV0','reuseF','noV0','noF','six','match7','write7','matchwrong','writewrong','matchnoise','writenoise','fullentropy','oldgate8','oldgate7','direct7','direct8']:
        res['damage_'+k]=w['A']-w[k]
    return res
def read_sem(case,mode,version):
    with np.load(out/f'{case}_sem_{mode}_{version}.npz') as f:
        zz={k:f[k].astype(float) for k in f.files if not k.startswith(('a_','q_','r_','d_','z8','a8x','ffn8'))}
    meta=json.loads((out/f'{mode}_{version}.json').read_text())
    jobs=np.array([t['t'] for t in meta]);i=np.arange(len(jobs))
    assert np.array_equal(i%2,[t['q'] for t in meta])
    a={k:x[i,jobs]-x[i,jobs^1] for k,x in zz.items()}
    p={k:x[i,4+jobs] for k,x in zz.items()}
    m={k:arr[::2] for k,arr in a.items()}
    select={k:arr[::2]-arr[1::2] for k,arr in a.items()}
    lp={k:arr[::2] for k,arr in p.items()}
    return meta,zz,m,select,lp
def sem(case,mode,version):
    meta,zz,m,select,lp=read_sem(case,mode,version)
    n=len(m['A']); t=Table(case,mode+'_'+str(version),24,n)
    counts=[]
    for label,w in [('m',m),('I',select),('logp',lp)]:
        for k,x in w.items():t.add(label+('_level_' if k.startswith('tok_') else '_')+k,x)
        for k,x in contrasts(w).items():t.add(label+'_'+k,x)
    cf=np.arange(n)^4
    for label in ['A','B','C','D','E','clampB','clampC','clampD','clampE','direct7','direct8','none8','write7','q8phrase','q8other','eq8phrase','eq8other','reuseV0','reuseF','noV0','omit789','allPred','allD16','tok_both','tok_f','tok_a']:
        pos=m[label]>0;pair=pos&pos[cf]
        t.add('acc_'+label,pos)
        t.add('pair_'+label,pair)
        t.add('prob_'+label,np.exp(lp[label]))
        ref='direct8' if label=='direct7' else 'A'
        ok=m[ref]>0
        t.add('net_'+label,ok.astype(float)-pos)
        t.add('pair_net_'+label,(ok&ok[cf]).astype(float)-pair)
        arr=dict(corrected=~pos&ok,spoiled=pos&~ok,remains=pos&ok,confidenceHigher=pos&ok&(lp[ref]>lp[label]),gapHigher=pos&ok&(m[ref]>m[label]),bothWrong=~pos&~ok)
        for k,v in arr.items():t.add(k+'_'+label,v)
        counts.append(dict(case=case,mode=mode,version=version,path=label,to=ref,prompts=n,correct=int(pos.sum()),pair=int(pair.sum()//2),**{k:int(v.sum()) for k,v in arr.items()}))
    table=t.finish()
    dump(f'{case}_sem_{mode}_{version}.csv',table)
    dump(f'{case}_scounts_{mode}_{version}.csv',counts)
    print(case,mode,version,' '.join(x['metric']+' %.4f'%x['est'] for x in table if x['metric'] in ['m_q8minus7','m_eq8minus7','m_d8minus7','m_wr8minus7','I_read','I_expert','m_expert','m_read','I_fact_P','I_fact_D','I_fact_T','I_fact_O','m_currentswap','m_historyswap']))
if __name__=='__main__':
    if sys.argv[1]=='natural':natural(*sys.argv[2:4])
    else:
        for case in sys.argv[1:]:
            for v in [0,1]:
                for mode in ['action','direct']:
                    if (out/f'{case}_sem_{mode}_{v}.npz').exists():sem(case,mode,v)
