"""Resample paired held-out document components within relations. Never resample token orders."""
import sys,os,json,csv,itertools
from pathlib import Path
import numpy as np
from collections import defaultdict
from natural_stream import WORK,fcsv,dump,sha
def read(p):return list(csv.DictReader(open(p)))
def js(p):return json.load(open(p))
def getkeys(d):
    idx=js(d/'input.json')
    order=idx['ordering']
    labels=[np.array([idx['group'][str(j)] for j in idx['split']['test_'+s]]) for s in order]
    a=np.array([np.stack([(x==g)/4 for g in sorted(set(x))]) for x in labels])
    assert a.shape==(4,10,40) and np.allclose(a.sum(2),1.)
    return order,a
def interval(b,out,nm):
    out[nm+'_lo'],out[nm+'_hi']=np.quantile(b,[.025,.975])
def pane(rng,n):
    return rng.multinomial(n,np.full(n,1/n),2000)/n
def bootdoc(a):
    return np.stack([pane(np.random.default_rng(5178+j),10)@m for j,m in enumerate(a)],1)
def val(x):return float(np.mean(x))
def analyze(out,folder):
    base=WORK/folder
    results=[];pooled=[];curves=[];byseed=[];guards=[]
    for meta in sorted(base.glob('*/L*/input.json')):
        d=meta.parent;names,mapping=getkeys(d)
        info=js(meta)
        model=d.parent.name
        layer=int(d.name[1:])
        cal=[]
        jobs=defaultdict(list)
        for path in sorted(d.glob('*/*/receipt.json')):
            x=js(path)
            assert x['finite'] and x['raw_hash']==sha(path.with_name('measure.npz'))
            key=x['source'],x['block'],x['optimizer'],x['lr']
            jobs[key].append((x,path.with_name('measure.npz')))
        for (src,b,opt,eta),trials in jobs.items():
            f=[np.load(str(p)) for x,p in trials]
            k=len(f);p=f[0]['points']
            assert len(set([tuple(u['points']) for u in f]))==1
            key=dict(model=model,layer=layer,source=src,block=b,opt=opt,eta=eta,seeds=k)
            def arr(name):return np.stack([u[name] for u in f]).astype(float)
            share=np.array([x['initial_share'] for x,_ in trials])
            assert np.allclose(share,share[0])
            par=arr('param');pp=arr('parallel');po=arr('orth');norm=arr('norm')
            err=np.abs(par-pp*share[:,None,:]-po*(1-share[:,None,:])).max()
            assert err<.0005,err
            n=arr('nll');acc=arr('accuracy');gap=arr('gap')
            rd=arr('common_all')
            assert n.shape==(k,5,2,4,40) and rd.shape==(k,5,5,128)
            doc=bootdoc(mapping)
            weights=pane(np.random.default_rng(13555),k)[:,:,None,None]*doc[:,None,:,:]
            # same seeds, fixed relation weights. bootstrap over complete 4-row document pairs.
            initial=n[:,0,0]-n[:,0,1]
            for j,t in enumerate(p):
                for x in range(k):
                    byseed.append(dict(**key,t=t,seed=trials[x][0]['seed'],param=val(par[x,j]),initial=val(initial[x]),
                        skip=val(n[x,j,0]),plus=val(n[x,j,1]),difference=val(n[x,j,0]-n[x,j,1]),
                        public_skip=val(rd[x,j,0]),public_plus=val(rd[x,j,1:])))
                l0,l1=n[:,j,0],n[:,j,1]
                dnote=dict(skip=l0,plus=l1,initial=initial,delta=l0-l1,
                     change_plus=l1-n[:,0,1],change_skip=l0-n[:,0,0],accdiff=acc[:,j,1]-acc[:,j,0],gapdiff=gap[:,j,1]-gap[:,j,0])
                samples={nm:np.einsum('bsra,sra->br',weights,raw) for nm,raw in dnote.items()}
                for r,name in list(enumerate(names))+[(-1,'all')]:
                    q=slice(None) if r<0 else slice(r,r+1)
                    row=dict(**key,target=name,t=t,share=val(share[:,q]),limiting_keep=1-val(share[:,q]),measured_keep=val(par[:,j,q]),
                        parallel=val(pp[:,j,q]),orth=val(po[:,j,q]),norm=val(norm[:,j,q]),comskip=val(rd[:,j,0]),complus=val(rd[:,j,1:][:,q]),maxerr=err)
                    si={a:v[:,q].mean(-1) for a,v in samples.items()}
                    for a,v in dnote.items():
                        row[a]=val(v[:,q]);interval(si[a],row,a)
                    row['keep_nll']=row['delta']/row['initial'] if row['initial_lo']>0 else ''
                    row['keep_nll_lo']=row['keep_nll_hi']=''
                    if row['keep_nll']!='':
                        ok=si['initial']>0
                        interval(si['delta'][ok]/si['initial'][ok],row,'keep_nll')
                    curves.append(row)
                    if t==64:results.append(row)
                    if t==64 and r<0:pooled.append(row)
                for branch in range(5):
                    cm=rd[:,:j+1,branch]-rd[:,:1,branch]
                    guards.append(dict(**key,t=t,arm=(['skip']+list(names))[branch],public_initial=val(rd[:,0,branch]),
                         current=val(rd[:,j,branch]),worst_mean=cm.mean(-1).max(),worst_p=(cm>.1).mean(-1).max(),
                         trials_ok=int(((cm.mean(-1).max(1)<=.01)&((cm>.1).mean(-1).max(1)<=.05)).sum())))
            for h in f:h.close()
    for name,rows in [('dynamics',curves),('at64',results),('pooled',pooled),('byseed',byseed),('guards',guards)]:fcsv(out/(name+'.csv'),rows)
    print('replay',len(pooled),len(curves),len(byseed))
def interventions(out,folder,other,extra):
    d=WORK/folder
    y=np.load(d/'raw.npz')
    idx=WORK/other/'qwen06/L19';rel,op=getkeys(idx);weights=bootdoc(op)
    orig=read(d/'interventions.csv')
    lookup={(q,s,b,float(x)):arr for (q,s,b,x),arr in zip(y['key'],y['loss'])}
    more=read(WORK/extra/'noiseonly.csv') if extra else []
    m={(z['target'],z['source'],z['block'],float(z['eta'])):z for z in more}
    rows=[]
    for s,b,eta in itertools.product(['other','copy','qa'],['Q','K','V','QK','QKV'],[.00005,.0001,.0002,.0004,.0008]):
        ll=np.stack([lookup[r,s,b,eta] for r in rel])
        cut,mean,full=ll[:,0],ll[:,1],np.nanmean(ll[:,2:],axis=1)
        z=dict(source=s,block=b,eta=eta,n_batches=15 if s=='other' else 16,cut=cut.mean(),mean=mean.mean(),full=full.mean())
        mt=[v for v in orig if v['source']==s and v['block']==b and float(v['eta'])==eta]
        for k,v in [('lost',cut-mean),('noise',full-mean),('net',full-cut)]:
            sample=np.einsum('brt,rt->br',weights,v).mean(1)
            z[k]=v.mean();interval(sample,z,k);assert np.isclose(z[k],np.mean([float(a[k]) for a in mt]))
        if more:
            for k in ('noiseonly','half_a','half_b'):z[k]=np.mean([float(m[r,s,b,eta][k]) for r in rel])
            z['noise_on_cut']=z['noiseonly']-z['cut']
            z['noise_on_split_mean']=z['full']-(z['half_a']+z['half_b'])/2.
            z['interaction']=z['noise']-z['noise_on_cut']
        z['linear_help']=np.mean([float(v['lin_out']) for v in mt])
        z['batch_sd']=np.mean([float(v['out_batch_sd']) for v in mt])
        z['count_netpos']=sum(float(v['net'])>0 for v in mt)
        rows.append(z)
    fcsv(out/'effects.csv',rows)
    if not more:return
    g=defaultdict(list)
    levels=read(WORK/extra/'projection.csv')
    for a in levels:
        g[(a['source'],a['block'],float(a['dose']),a['setting'][:6])].append(a)
    tab=[]
    for (s,b,x,t),samples in sorted(g.items()):
        z=dict(source=s,block=b,dose=x,case=t,n=len(samples),passed=sum(a['within']=='True' for a in samples))
        for key in ('norm','kappa','dnll','dc','harm'):z[key]=np.mean([float(a[key]) for a in samples])
        tab.append(z)
    fcsv(out/'projected.csv',tab)
if __name__=='__main__':
    dest=WORK/sys.argv[1];dest.mkdir()
    if sys.argv[2]!='-':analyze(dest,sys.argv[2])
    if len(sys.argv)>3:interventions(dest,sys.argv[3],'replay1',sys.argv[4] if len(sys.argv)>4 else None)
