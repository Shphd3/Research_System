"""Verify the frozen record with no forward passes and no imports from generation / analysis code.
Usage after env.sh: python $EV_CODE/audit16.py [--write]
--write updates only the three small verification tables. Omit it for read-only checks.
"""
import os,csv,sys,json,hashlib,itertools
from functools import lru_cache
from pathlib import Path
import numpy as np
out=Path(os.environ['EV_OUT']); log=Path(os.environ['EV_LOG'])
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as fd:
        for part in iter(lambda:fd.read(1024*1024),b''):h.update(part)
    return h.hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def emit(name,rows):
    p=log/(name+'.csv')
    if '--write' in sys.argv:
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    else:
        a=read(p)
        assert len(a)==len(rows)
        for q,r in zip(a,rows):
            for k,val in r.items():
                if isinstance(val,(float,np.floating)):assert abs(float(q[k])-val)<1.e-8,(name,k,q[k],val)
                else:assert q[k]==str(val),(name,k,q[k],val)
def frozen():
    # Match the initial observation table using the four archived Markdown originals.
    # The working documents must be *exactly* the canonical rendering of those bytes.
    from math_format16 import verify
    recorded=verify(log,out)
    print('verified original and formatted markdown',len(recorded),flush=True)
    ledger=[]
    for x in sorted(out.glob('*.sha256')):
        for row in x.read_text().splitlines():
            h,path=row.split('  ',1);f=Path(path)
            body=recorded[f] if f in recorded else f.read_bytes()
            mode='current'  # at the original, pre-format check
            if digest(body)!=h:
                if x.name=='struct_before.sha256' and f.name=='structure16.py':
                    body=(out/'struct_attempt01.py').read_bytes();mode='initial_attempt'
                else:
                    end=next((j+1 for j,c in enumerate(body) if c==10 and digest(body[:j+1])==h),None)
                    assert end is not None,(f,x)
                    mode='append_only_prefix';body=body[:end]
            assert digest(body)==h
            ledger.append(dict(record=x.name,file=f.name,verified_bytes=len(body),mode=mode,sha256=h))
    emit('frozen_checks',ledger)
    print('prior hashes',len(ledger),flush=True)
    prior=set()
    def identifier(x):return digest(np.array(x[:128],dtype='<i4').tobytes())
    for name in ('1221_loopstudy','1221_read8v7'):
        for file in (out.parent/name).glob('data_*.npz'):
            prior.update(identifier(a) for a in np.load(file)['ids'])
    for row in np.load(out.parent/'1221_loopstudy/matched.npz')['ids']:
        prior.update((identifier(row),identifier(row[384:])))
    idx=read(out/'documents_index.csv')+read(out/'heldout_index.csv')
    seen=set()
    for s in read(log/'documents.csv')+read(log/'heldout.csv'):
        tag=s['split'];f=out/(tag+'.npz')
        assert sha(f)==s['sha256']
        x=np.load(f);ids=x['ids'];item=[q for q in idx if q['split']==tag]
        assert ids.shape==(int(s['documents']),int(s['tokens'])) and len(ids)==len(item)
        for j,p in enumerate(item):
            h=identifier(ids[j])
            assert p['prefix']==h and p['row']==str(x['row'][j]) and int(p['slot'])==j
            assert h not in prior and h not in seen
            seen.add(h)
    print('disjoint 128-token prefixes including fit and pilot',len(seen),'prior',len(prior),flush=True)
    reg={i['id']:Path(i['locations'][0]['path']) for i in json.load(open(log/'assets.json'))['assets']}
    for r in read(log/'weights.csv'):
        f=reg[r['checkpoint']];assert f.stat().st_size==int(r['bytes']) and sha(f)==r['sha256'],r
    arrays=[];total=0
    assert not list(out.glob('*.part'))
    for f in sorted(out.glob('*.npz')):
        with np.load(f,allow_pickle=False) as vals:
            num=0
            for k in vals.files:
                x=vals[k]
                if x.dtype.kind in 'uifb':
                    assert np.isfinite(x).all(),(f,k)
                    num+=1
            total+=num
            arrays.append(dict(file=f.name,bytes=f.stat().st_size,arrays=len(vals.files),numeric=num,sha256=sha(f)))
    emit('arrays',arrays)
    print('finite NPZ',len(arrays),total,'numeric arrays',sum(x['bytes'] for x in arrays),'bytes',flush=True)
@lru_cache(maxsize=2)
def source(p):
    with np.load(out/(p+'.npz')) as f:return {k:v.astype('float64') for k,v in f.items()}
@lru_cache(maxsize=6)
def summary(p):
    return {r['metric']:r for r in read(log/(p+'.csv'))}
def norm(x,n):
    return np.asarray(x,dtype=np.float64).reshape(n,-1).mean(1)
@lru_cache(maxsize=3)
def draws(n):
    return np.random.default_rng(73061+n).integers(0,n,size=(8000,n),dtype='int32')
stats=[]
def check(p,key,x,den=None,interval=False):
    q=summary(p)[key];n=int(q['groups'])
    a=norm(x,n);b=norm(den,n) if den is not None else np.ones_like(a)
    expected=float(q['est']);val=a.sum()/b.sum()
    assert abs(val-expected)<1.e-8,(p,key,val,expected)
    lo=hi=''
    if interval:
        ix=draws(n)
        d=a[ix].sum(1)/b[ix].sum(1)
        lo,hi=np.percentile(d,[2.5,97.5])
    stats.append(dict(file=p,metric=key,groups=n,targets=q['targets'],mean=val,error=abs(expected-val),original_lo=q['lo'],original_hi=q['hi'],alternate_lo=lo,alternate_hi=hi))
def shapley(parts,fun):
    # Uniform random orders via all permutations; sums over immediately adjacent endpoint transitions.
    result={t:0. for t in parts}
    seen=0
    for order in itertools.permutations(parts):
        idx='';start=fun(idx)
        for t in order:
            idx=''.join(k for k in parts if k in idx+t)
            stop=fun(idx);result[t]=result[t]+stop-start;start=stop
        seen+=1
    values={k:x/seen for k,x in result.items()}
    assert abs(sum(values.values())-fun(parts)+fun('')).max()<1.e-7
    return values
def verify_panels():
    case='base-15259_'
    p=case+'store_web'; z=source(p)
    for k in ['F4','K4F4','V0','K7','simple','joint','fixed','doc','block','D16','truth']:
        check(p,'loss_'+k,z['ce_'+k]-z['native'],interval=(k in ['joint','block','D16']))
        check(p,'F_'+k,z['F_'+k],z['F_ref'])
        check(p,'R_'+k,sum(z['R'+t+'_'+k] for t in '789'),sum(z['R'+t+'_ref'] for t in '789'))
    check(p,'global_fraction',z['ce_joint']-z['ce_doc'],z['ce_joint']-z['ce_block'],True)
    check(p,'recovered_D16',z['ce_block']-z['ce_D16'],z['ce_block']-z['native'],True)
    check(p,'Denergy_D16',z['D_ref']-z['D_D16'],z['D_ref'],True)
    for tag in ['web','hold','news']:
        p=case+'bridge_'+tag;z=source(p)
        for k in 'ABCDE':
            check(p,'loss_'+k,z['ce_'+k]-z['ce_ref'],interval=(tag=='web'))
        check(p,'ce_G8minus7',z['ce_none8']+z['ce_full7']-z['ce_full8']-z['ce_none7'],interval=True)
        check(p,'ce_interact',z['ce_B']+z['ce_C']-z['ce_D']-z['ce_A'])
        for name in ['parts','origin']:
            s=case+name+'_'+tag
            if not (out/(s+'.npz')).exists():continue
            u=source(s)
            sh=shapley('OPDT',lambda key:-u['fact'+(key or 'old')])
            for k,h in zip('OPDT',['direct','f0','mid','v7']):
                check(s,'part_'+k if name=='parts' else 'ce_'+h,sh[k])
            assert abs(u['factOPDT']-z['ce_A']).mean()<.001
        s=case+'response_'+tag;u=source(s)
        for name in ['AB','DE']:
            w=shapley('HSIG',lambda key:-u[name+'_f'+(key or 'z')][...,0])
            check(s,name+'_loss_FFN',sum(w[k] for k in 'SIG'),interval=tag=='web')
            check(s,name+'_loss_IminusG',w['I']-w['G'])
        s=case+'distance_'+tag;u=source(s)
        check(s,'loss_twiceV0',u['ce_twiceV0']-u['ce_A9a'],interval=True)
    for t in ['web','hold']:
        p=case+'repeat_'+t;z=source(p);data=source(t)['ids'].astype(int)
        rr,jj,pos=[z[k].astype(int) for k in ['row','j','slot']]
        assert np.array_equal(z['target'],data[rr,129+jj])
        assert np.array_equal(z['target'],data[rr,pos])
        assert ((data[rr,:128]==z['target'][:,None]).sum(1)==1).all()
        assert (pos<128).all()
        assert abs(z['ce_A']-source(case+'bridge_'+t)['ce_A'][rr,jj]).mean()<.001
        for prefix,mask in [('',np.ones(len(rr),bool)),('strict_',z['strict'].astype(bool))]:
            hits=np.unique(rr[mask],return_inverse=True)[1];d=np.bincount(hits)
            for key in ['ce_use7mass','ce_vs_shiftEq']:
                base='ce_A' if key=='ce_use7mass' else 'ce_shiftEq'
                check(p,prefix+key,np.bincount(hits,(z['ce_use7mass']-z[base])[mask]),d,True)
            a,b,e,r,w=[z['target']==z['top_'+k] for k in ['A','B','E','use7mass','shiftEq']]
            c={k:int(sum(mask&m)) for k,m in {'fix':a&~r,'hurt':r&~a,'picked':a&~b&~e&~r&w,'reverse':~a&b&e&r&~w}.items()}
            print(p,prefix,len(d),int(mask.sum()),c,flush=True)
    for case in ['base-15259','base-30518']:
        p=case+'_struct_challenge';z=source(p)
        for name in ['V7','F','R']:
            check(p,name+'_solve',z[name+'_solve'],z[name+'_ref'])
        check(p,'loss_solve',z['loss_solve'],interval=True)
        for tag in ['challenge','long']:
            p=case+'_joint_'+tag
            if not (out/(p+'.npz')).exists():continue
            a=source(p)
            if tag=='long':
                check(p,'loss_solve_A',a['nll_solve_A']-a['nll_native_A'],interval=True)
                assert 'nll_solve_B' not in a
                continue
            check(p,'read_gap_solve',a['nll_solve_B']-a['nll_solve_A']+a['nll_native_A']-a['nll_native_B'],interval=True)
        for t in ['fresh','maxctx','news']:
            p=case+'_live_'+t;z=source(p)
            for b in ['solve','writer','oldBoth','oldF','oldK','two']:
                check(p,'loss_'+b,z['nll_'+b]-z['ref'],interval=b=='solve')
                check(p,'flip_'+b,z['top_'+b]!=z['winner'])
            assert float(summary(p)['loss_solve']['hi'])<.001
            if case.endswith('15259') and t!='news':
                for r in read(log/(case+'_stream_'+t+'.csv')):
                    q=int(r['T']);k=512*(5*min(q,256)+5*q)
                    n=int(r['batch']);mode=r['mode'];tokens=int(r['targets'])//n
                    removed={'native':0,'solve':512,'writer':768,'table':511,'writerTable':1279}[mode]
                    assert int(r['cache_bytes'])==n*4*(k-q*removed)
                    same={'native':'truth','table':'truth','writerTable':'writer'}.get(mode,mode)
                    b=source(case+'_stream_'+t)
                    assert abs(b[mode]-z['nll_'+same][:n,-tokens:]).mean()<.001
                    assert np.array_equal(b['top_'+mode],z['top_'+same][:n,-tokens:])

def verify_tasks():
    for case in ['base-15259','base-30518']:
        for tag in ['action_0','reserved_0','action_1','direct_0','actionshift_0','reservedshift_0']:
            meta=json.loads((out/(tag+'.json')).read_text())
            a=np.array([q['t'] for q in meta]);i=np.arange(len(a))
            assert len(a)==768 and np.array_equal(a,i//8%2)
            assert np.array_equal([q['q'] for q in meta],i%2)
            assert np.array_equal([q['g'] for q in meta],i//32)
            for j,z in enumerate(meta):
                assert z['ids'][:-9]==meta[j^1]['ids'][:-9]
                assert (z['ids'][-9:]==meta[j^8]['ids'][-9:]) and len(z['ids'])==137
                assert z['labels']==meta[j^8]['labels']
            def gap(x): return x[i,a]-x[i,1-a]
            p=case+'_alloc_'+tag
            z=source(p)
            for t in '789':
                scores={k[1:]:gap(v) for k,v in z.items() if k.startswith(t)}
                sh=shapley('HBCWOR',lambda key:scores[key or 'z'])
                for k in 'HBCWOR':
                    check(p,'m_'+t+k,sh[k],interval=t+k in ['8B','8W','9W'])
            p=case+'_carry_'+tag
            if not (out/(p+'.npz')).exists():continue
            z=source(p);cross=source(case+'_cross_'+tag)
            for k in 'ABCDE':
                assert abs(z[k+'00'][:,:8]-cross['out_'+k][:,:8]).mean()<.001
            mg={k:gap(v) for k,v in z.items() if v.ndim>1}
            for label,suff in [('m',lambda x:x[::2]),('I',lambda x:x[::2]-x[1::2])]:
                d0=suff(mg['A00']-mg['B00']);d1=suff(mg['A11']-mg['B11'])
                d2=suff(mg['A10']-mg['B10']);d3=suff(mg['A01']-mg['B01'])
                alt={q:suff(mg['A'+q]-mg['B'+q]) for q in ['att0','att1','all0','all1','norm','par','animal']}
                for key,vec in dict(own=d0,T=(d0-d1)*.5,M=(d0+d1)*.5,U=(d0+d3-d2-d1)*.25,Q=(d0+d2-d3-d1)*.25,
                                    att=(alt['att0']-alt['att1'])*.5,all=(alt['all0']-alt['all1'])*.5,
                                    norm=(d0-alt['norm'])*.5,animal=(d0-alt['animal'])*.5,par=(d0-alt['par'])*.5).items():
                    check(p,label+'_'+key+'_AB',vec,interval=key in ['own','T','U','all'])
            if tag.startswith('action_'):
                p=case+'_sem_'+tag;z=source(p)
                check(p,'m_read',(gap(z['A'])-gap(z['B']))[::2],interval=True)
                for key in ['q','d','wr','eq']:
                    v=gap(z[key+'8phrase'])-gap(z[key+'8other'])-gap(z[key+'7phrase'])+gap(z[key+'7other'])
                    check(p,'m_'+key+'8minus7',v[::2],interval=True)
                check(p,'m_expert',(gap(z['A'])-gap(z['C']))[::2],interval=True)
                check(p,'I_read',((gap(z['A'])-gap(z['B']))*(1-2*(i%2))).reshape(-1,2).sum(1))
    # Refit the direct-to-action probes with an augmented least-squares solver
    case='base-15259';tr=source(case+'_native_direct_1');ev=source(case+'_native_action_0')
    q=json.loads((out/'direct_1.json').read_text())[::2];y=np.array([2*v['g']+v['t'] for v in q])
    for t in [0,7,8]:
        x=tr['x'+str(t)][::2];test=ev['x'+str(t)][::2];n=len(x);eye=np.eye(48)[y]
        x0=x.mean(0);ss=x.std(0).clip(min=1.e-7);X=(x-x0)/ss
        X=np.concatenate((X,np.eye(384)*np.sqrt(.01*n)))
        Y=np.concatenate((eye-eye.mean(0),np.zeros((384,48))))
        score=(test-x0)/ss@np.linalg.lstsq(X,Y,rcond=None)[0]+eye.mean(0)
        gaps=score[np.arange(n),y]-score[np.arange(n),y^1]
        assert abs(gaps-source(case+'_probes')['direct0_'+str(t)]).max()<1.e-7
        print('direct-to-action',t,'pair',int((gaps>0).sum()),'free48',int((score.argmax(1)==y).sum()))
def main():
    frozen();verify_panels();verify_tasks()
    emit('crosschecks',stats)
    print('verified',len(stats),'effects,',sum(r['alternate_lo']!='' for r in stats),
          'alternate intervals, maximal point error',max(r['error'] for r in stats))
if __name__=='__main__':main()
