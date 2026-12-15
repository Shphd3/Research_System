"""Exact Gram-based estimands. Keep the squared cluster mean and mean square separate."""
import json,sys,csv,os,math,itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
from natural_stream import WORK,BASE,fcsv,dump,sha
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'1214_evidence_gradient'))
from panel import OLD,CONFIG,MANIFEST
from analyze import partition,REL,P,bootmatrix,read,behavior
from overlap_metrics import common_eigen
BLOCKS=['Q','K','V','QK','QKV']
RANKS=[2,4,8,16,32,64,'span']
def ratio(x,y):return x/np.maximum(y,1e-30)
def groupmatrix(rows,t):
    return np.stack([[float(rows[i]['stratum']==a) for i in t] for a in REL])/40
def weights(rows,indices):
    return np.stack([np.array([float(rows[i]['stratum']==a) for i in indices]) for a in REL])
def proj(g,c,t):
    eig,u=common_eigen(g[np.ix_(c,c)],len(c))
    return (u.T@g[np.ix_(c,t)]/np.sqrt(eig[:,None])).T, eig
def blockgram(file,b):
    return sum(file[k] for k in b)
def col(kp):
    return np.quantile(kp,[.025,.975],axis=0)
def overlap(rows,g,c,t,b,D,ident,rngs,focus):
    X,eig=proj(g,c,t);M=groupmatrix(rows,t);T=g[np.ix_(t,t)]
    assert np.allclose(M.sum(1),1) and len(t)==160
    W=np.vstack([P,np.eye(4)])
    ct=T.diagonal()
    assert (ct>0).all()
    d0=(M@T*M).sum(1);d1=M@ct
    lookup=['all']+REL
    out=[];samples=[];boot={}
    for rank in RANKS:
        r=len(eig) if rank=='span' else rank
        if r>len(eig):continue
        R=X[:,:r]
        pn=(R**2).sum(1)
        n0=((M@R)**2).sum(1);n1=M@pn
        for est,num,den in [('mean_grad',n0,d0),('event',n1,d1),('mean_share',M@(pn/ct),np.ones(4))]:
            projected=W@num;full=W@den;k=ratio(projected,full)
            assert k.max()<=1.0001 and k.min()>=0,(est,rank,b,k.max())
            for i,key in enumerate(lookup):
                out.append(dict(**ident,block=b,rank=rank,retained=r,ref_energy=eig[:r].sum()/eig.sum(),random_expectation=r/D,
                         mode=est,relation=key,projected=projected[i],total=full[i],kappa=k[i],
                         energy_fraction=(P[i-1]*den[i-1]/full[0] if i and est!='mean_share' else '')))
        if rank==8:
            # Document bootstrap conditional on frozen bases. One draw per named document pair.
            am=rngs
            bsnum=np.einsum('nct,tn->nc',am,pn[:,None]) if False else (am@pn)
            bsden=am@ct
            z0=(am@R)
            mn=(z0*z0).sum(2);md=((am@T)*am).sum(2)
            for est,num,den in [('event',bsnum,bsden),('mean_grad',mn,md),('mean_share',am@(pn/ct),np.ones_like(bsden))]:
                boot[est]=(num@W.T)/(den@W.T)
            for j,ix in enumerate(t):
                s=rows[ix]
                samples.append(dict(**ident,block=b,relation=s['stratum'],group=s['group'],line=s['line'],order=s['order'],
                   loss=s['nll'],projected=pn[j],total=ct[j],kappa=pn[j]/ct[j]))
    return out,samples,boot
def cross(rows,g,t,fit,ident,b):
    u=groupmatrix(rows,t)
    den=np.diag(u@g[np.ix_(t,t)]@u.T)
    out=[]
    fs=groupmatrix(rows,fit)
    direction=u@g[np.ix_(t,fit)]
    fnorm=np.diag(fs@g[np.ix_(fit,fit)]@fs.T)
    for m,key in enumerate(REL):
        for j,val in enumerate(REL):
            indices=fs[j]>0
            y=direction[m,indices]
            rx=y/den[m]
            cosine=np.mean(y)/np.sqrt(den[m]*fnorm[j])
            perrow=y/(np.sqrt(den[m])*np.sqrt(g.diagonal()[fit[indices]]))
            # Independent fit row j sent to target mean i. Full within-target event readout also retained.
            h=g[np.ix_(t[u[m]>0],fit[indices])]
            rho_event=h/g.diagonal()[t[u[m]>0],None]
            out.append(dict(**ident,block=b,target=key,source=val,mean_dot=y.mean(),target_norm2=den[m],
              source_norm2=fnorm[j],rho=rx.mean(),mean_rho2=np.mean(rx**2),square_mean=rx.mean()**2,
              signed_cos=cosine,cos_row=perrow.mean(),event_rho=rho_event.mean(),event_mean_rho2=(rho_event**2).mean(),
              row_pos=(y>0).mean(),per_row_sd=np.std(rx,ddof=1)))
    return out
def moments(rows,g,t,fit,c,ident,b):
    # Conditional references on the fit split. The target is defined by independent evaluation gradients.
    M=groupmatrix(rows,t);T=g[np.ix_(t,t)]
    u=M/np.sqrt(np.diag(M@T@M.T))[:,None]
    fitrel=groupmatrix(rows,fit)
    out=[];sig=[]
    for j,rel in enumerate(REL):
        # Empirical positive sign denotes a descent update helping the target.
        loc={'public':c,**{r:fit[k>0] for r,k in zip(REL,fitrel)}}
        v={r:u[j]@g[np.ix_(t,h)] for r,h in loc.items()}
        for source,z in v.items():
            out.append(dict(**ident,block=b,target=rel,source=source,n=len(z),docs=len({rows[l]['group'] for l in loc[source]}),
               mean=z.mean(),sd=z.std(ddof=1),moment2=(z**2).mean(),pos=(z>0).mean(),target_norm=np.sqrt(np.diag(M@T@M.T)[j])))
        # No conditional renormalization after cutting a source; scenarios are not measured frequencies.
        for prob in [.05,.2,.5]:
            w={'public':1-prob,**dict(zip(REL,P*prob))}
            for variant,enabled in [('all',list(v)),('no_public',REL),('no_other',['public',rel]),('own',[rel])]:
                mu=sum(w[k]*v[k].mean() for k in enabled)
                sq=sum(w[k]*(v[k]**2).mean() for k in enabled)
                nu=sq-mu*mu
                assert nu>0
                sig.append(dict(**ident,block=b,target=rel,p=prob,arm=variant,mu=mu,nu=nu,S32=32*mu**2/nu,S8192=8192*mu**2/nu,
                            miss32=(1-prob*P[j])**32,miss8192=(1-prob*P[j])**8192))
    return out,sig
def answer(rows,probe,full,model):
    idx={(z['line'],z['mode'],z['cand']):z for z in full}
    first={(x['line'],x['changed']):x for x in rows+probe if x['kind']=='qa'}
    seq=[]
    for x in rows:
        if x['kind']!='qa':continue
        line=x['line']
        r={k:x[k] for k in ['line','split','fact','group','order','stratum','nll','gap','equal_span']}
        r['model']=model
        for mode in ['orig','swap','neutral']:
            a,b=[idx[line,mode,j] for j in [0,1]]
            if mode=='orig':r.update(n=a['n'],nt=b['n'],equal=a['n']==b['n'],tokens_loss=a['loss'],nll_all=a['loss']/a['n'])
            orientation=-1 if mode=='swap' else 1
            for typ,f in [('joint',lambda y:y['loss']),('avg',lambda y:y['loss']/y['n']),('first',lambda y:y['first'])]:
                r[mode+'_'+typ]=orientation*(f(b)-f(a))
            r[mode+'_same']=a['samepos']
        r['swap_first_original_batch']=-first[line,True]['gap']
        seq.append(r)
    out=[]
    for split in sorted({x['split'] for x in seq}):
        for how in ['all','equal']:
            for key in ['all']+REL:
                groups=defaultdict(list)
                for z in seq:
                    if z['split']==split and (key=='all' or z['stratum']==key) and (how=='all' or (z['equal'] and z['swap_same'])):
                        groups[z['fact']].append(z)
                # Apply position matching to both orders.
                g=[v for v in groups.values() if len(v)==2]
                if not g:continue
                flat=sum(g,[])
                for metric in ['joint','avg','first']:
                    def cnt(conds):
                        return sum(all(x[m+'_'+metric]>0 for x in v for m in conds) for v in g)
                    out.append(dict(model=model,split=split,relation=key,subset=how,metric=metric,facts=len(g),pairs=len({x['group'] for x in flat}),
                         nll_first=np.mean([x['nll'] for x in flat]),nll_all=sum(x['tokens_loss'] for x in flat)/sum(x['n'] for x in flat),
                         n_tokens=sum(x['n'] for x in flat),base=cnt(['orig']),neutral=cnt(['orig','neutral']),
                         evidence=cnt(['orig','swap']),both=cnt(['orig','swap','neutral'])))
    return seq,out

def main(folder,dest,models,partial=False):
    dest.mkdir(exist_ok=False,parents=True)
    result=defaultdict(list);checks=[];resamples={}
    for name in models:
        raw=folder/name
        rows=read(raw/'rows.jsonl');tests=read(raw/'probes.jsonl')
        t=partition(rows,'qa','tail_eval');fit=partition(rows,'qa','tail_fit')
        rng=bootmatrix([rows[i] for i in t])
        if not partial:
            for path,h in json.load(open(raw/'complete.json'))['files'].items():assert sha(raw/path)==h
            a,d=answer(rows,tests,read(raw/'answer.jsonl'),name)
            result['answer_per_query']+=a;result['answer']+=d
            (dest/name).mkdir()
            behavior(dest/name,rows+tests)
        refs={k:partition(rows,k,'common_fit') for k in ['qa','copy','text']}
        for layer in CONFIG['checkpoints'][name]['layers']:
            base=dict(model=name,layer=layer)
            d=raw/f'L{layer}';prev=OLD/'models'/name/f'L{layer}'
            ch=json.load(open(d/'checks.json'))
            if not partial:
                for ref in ['qa','copy']:
                    z=np.load(d/ref/'a_per_query.npz')
                    a=z['a_r8']
                    for relation in ['all']+REL:
                        f=(z['stratum']==relation) if relation!='all' else np.ones(len(t),bool)
                        r=defaultdict(list)
                        for ix in np.flatnonzero(f):
                            r[z['pair'][ix]].append(ix)
                        op=np.array([[1.0/len(idx) if i in idx else 0. for i in range(len(t))] for idx in r.values()])
                        def avg(y):return float(np.mean(y[f]))
                        vals=dict(A=a.mean(1),dNLL=z['remove_common_delta_nll'],dMass=z['remove_common_delta_mass'],rNLL=z['remove_random_delta_nll'],minus_random=z['common_minus_random_nll'])
                        pairdraw=np.random.default_rng(1214).multinomial(len(op),[1/len(op)]*len(op),size=2000)/len(op)
                        ci={}
                        for k,y in vals.items():
                            lo,hi=col(pairdraw@(op@y));ci[k+'_lo']=lo;ci[k+'_hi']=hi
                        result['A'].append(dict(**base,ref=ref,relation=relation,mean=avg(a),p10=np.quantile(a[f],.1),median=np.median(a[f]),p90=np.quantile(a[f],.9),pos=avg(a>0),queries=f.sum(),heads=a.shape[1],mass=avg(z['full_mass']),**{k:avg(v) for k,v in vals.items() if k!='A'},**ci))
            for objective in ['nll'] if partial else ['nll','margin']:
                readouts={}
                if objective=='margin':
                    order=np.array(json.load(open(d/'margin_index.json')));assert (np.arange(len(order))==order).all()
                with np.load(d/('grams.npz' if objective=='nll' else 'margin.npz')) as data:
                    pars={k:data[k] for k in 'QKV'}
                for b in BLOCKS:
                    g=blockgram(pars,b)
                    D=sum(ch['dims'][k] for k in b)
                    ix=dict(**base,objective=objective)
                    result['cross']+=cross(rows,g,t,fit,ix,b)
                    readouts[b]={}
                    for ref in (['qa','copy','text'] if objective=='nll' else ['qa','copy']):
                        key=dict(**ix,ref=ref)
                        if objective=='nll':
                            one,two=moments(rows,g,t,fit,refs[ref],key,b)
                            result['moments']+=one;result['S_scenario']+=two
                        a,s,r=overlap(rows,g,refs[ref],t,b,D,key,rng,None)
                        result['overlap']+=a;result['event']+=s
                        readouts[b][ref]=r
                        for est,arr in r.items():
                            resamples[f'{name}@{layer}@{objective}@{ref}@{b}@{est}']=arr
                        if objective=='nll' and ref=='qa' and b=='QKV':
                            old=json.load(open(prev/'kappa.json'))['tail']['eval']['ranks']
                            for z in a:
                                rank=str(z['rank'])
                                if z['mode']=='mean_grad' and z['relation']=='all' and rank in old:
                                    checks.append(dict(**base,rank=z['rank'],old=old[rank]['kappa'],replica=z['kappa'],diff=z['kappa']-old[rank]['kappa'],gram_relative=ch['gram_relative_error'],nllmax=ch['max_nll_difference']))
                                    assert abs(checks[-1]['diff'])<.001
                    for est in ['event','mean_grad','mean_share']:
                        a=readouts[b]['qa'][est];cp=readouts[b]['copy'][est];evt=readouts[b]['qa']['event']
                        for k,arr in [('qa',a),('copy',cp),('qa-copy',a-cp),('qa-event',a-evt)]:
                            lo,hi=col(arr[1:])
                            for j,colname in enumerate(['all']+REL):
                                result['boot'].append(dict(**ix,block=b,mode=est,measure=k,relation=colname,estimate=arr[0,j],lo=lo[j],hi=hi[j],n=2000))
                print('analysis',name,layer,objective)
    result['replication']=checks
    if all(n in models for n in ['a0_05b','a0_19b','a0_37b']):
        for k,arr in resamples.items():
            if not k.startswith('a0_05b@'):continue
            _,l,obj,ref,b,est=k.split('@')
            combo=np.mean([resamples[n+'@'+k.split('@',1)[1]] for n in ('a0_05b','a0_19b','a0_37b')],axis=0)
            lo,hi=col(combo[1:])
            for j,colname in enumerate(['all']+REL):result['a0_avg'].append(dict(objective=obj,ref=ref,block=b,mode=est,relation=colname,estimate=combo[0,j],lo=lo[j],hi=hi[j]))
    for k,v in result.items():fcsv(dest/f'{k}.csv',v)
    np.savez_compressed(dest/'boot.npz',**resamples)
    dump(dest/'audited.json',dict(models=models,max_kappa_delta=max(abs(r['diff']) for r in checks),rank_comparisons=len(checks),code=sha(Path(__file__))))
if __name__=='__main__':
    partial=sys.argv[1]=='historical'
    main(BASE/'1214_evidence_gradient/run1' if partial else WORK/sys.argv[1],WORK/sys.argv[2],sys.argv[3:],partial)
