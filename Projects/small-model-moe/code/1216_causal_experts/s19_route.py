"""Swap only the question-dependent states. Retain all worlds and both labels."""
import csv,sys
import torch
from util import ROOT,HERE,json,shutil,np,seal,sha,save
from badge_audit import restore,summarize,reverse_query,datasets
from question_swap import paired
from real_results import verify,dump

def verify_pairs():
    raw={}
    for s in (14,17):
        d=ROOT/f's{s}_summary'
        verify(d)
        raw[s]={(int(t['world']),t['arm']):t for t in csv.DictReader(open(d/'worlds.csv'))}
    cases={}
    for j in range(31,39):
        a='risk_all_10_operator_gated_both_unit_4_128_gridpast1'
        b=a.replace('operator_','nonlinear_')
        assert raw[14][j,a]==raw[17][j,a]
        cases[j]=[raw[17][j,a],raw[17][j,b]]
        d=[json.load(open(p)) for s in (14,17)
           for p in (ROOT/f's{s}_w{j}').glob(f's{2000+j}_*/metrics.json') if s==17 or a in str(p)]
        assert len(d)==5
        assert all(len({r[k] for r in d})==1 for k in ('trunk_sha256','stream_sha256','budget','updates'))
    delta=np.array([[float(a[k])-float(b[k]) for k in ['odd','nll']]for a,b in cases.values()])
    lo,hi=np.quantile(delta[np.random.default_rng(31).integers(0,8,(100000,8))].mean(1),[.025,.975],0)
    return cases,dict(n=8,delta=delta.mean(0).tolist(),lo=lo.tolist(),hi=hi.tolist(),
                      win=[int((delta[:,0]>0).sum()),int((delta[:,1]<0).sum())],groups=['odd','nll'])

@torch.no_grad()
def compare(m,pack,folder,batch):
    data,_,meta=pack
    alt=reverse_query(data,meta,folder)
    y=data[:,34].cpu().numpy();target=alt[:,34].cpu().numpy()
    z=meta[:,0].cpu().numpy()
    rec={}
    for x,v in zip(data.split(batch),alt.split(batch)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            got=paired(m,x[:,:-1],v[:,:-1])
        for k,val in got.items():
            assert val.ndim==1 and val.size(0)==x.size(0)
            rec.setdefault(k,[]).append(val)
    rec={k:torch.cat(v).cpu().numpy()for k,v in rec.items()}
    result={}
    for key,pred in rec.items():
        for g,i in [('old',y),('new',target)]:
            result[f'{key}_{g}']=summarize(i,pred,z)['odd']
    return result,dict(rec,gold=y,changed=target,kind=z)

def run(tag):
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    tables,summary=verify_pairs()
    dst=ROOT/tag;dst.mkdir()
    for f in ('question_swap.py','s19_route.py','badge_audit.py'):shutil.copy(HERE/f,dst/f)
    save(dst/'s17.json',summary)
    stats=[]
    for w,rows in tables.items():
        source=f'corpus_badge{w}'
        train=ROOT/f's17_w{w}'
        cached=ROOT/(train.name+'_eval_badge')
        for folder in (ROOT/source,train,cached):verify(folder)
        pack=datasets(source,'eval','cuda')
        for info in rows:
            a=info['arm']
            name=f's{w+2000}_{a}'
            leaf=train/name
            m=restore(leaf)
            score,data=compare(m,pack,ROOT/source,json.load(open(leaf/'config.json'))['batch'])
            assert score['original_old']==float(info['odd'])
            prev=np.load(cached/(name+'_factors.npz'))
            for k,j in [('original','raw'),('alternative','alternate')]:
                assert np.array_equal(data[k],prev[j])
            np.savez_compressed(dst/(name+'.npz'),**data)
            print(w,a,score['keep_memory_new'],score['only_memory_new'],flush=True)
            stats.append(dict(world=w,arm=a,**score))
    dump(dst/'worlds.csv',stats)
    out=[]
    for arm in [x['arm'] for x in tables[31]]:
        matched=[p for p in stats if p['arm']==arm]
        assert len(matched)==8
        for name in score:
            y=[r[name]for r in matched]
            out.append(dict(arm=arm,condition=name,pairs=8*4096,passed=int(sum(y)*4096),
                       mean=np.mean(y),minimum=min(y),maximum=max(y)))
    dump(dst/'scores.csv',out)
    seal(dst,dict(source='s17',certificate=sha(ROOT/'s17_summary/manifest.json')))

if __name__=='__main__':run(sys.argv[1])
