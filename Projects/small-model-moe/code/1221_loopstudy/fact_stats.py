from stats import *
O,L=map(Path,sys.argv[1:3])
facts=json.loads((O/'facts.json').read_text())
w=weights(64)
summary=[];interv=[];pairs=[];probes=[];items=[];ex=[]
def group(x):return x.reshape(64,-1).mean(1)
def probe(h,y,g,style):
    x=unit(h.astype('f8'));sc=np.zeros((len(x),8))
    for st in range(2):
        for fold in range(4):
            tr=(style!=st)&(g%4!=fold);te=(style==st)&(g%4==fold)
            m=x[tr].mean(0)
            t=x[tr]-m
            sy=np.eye(8)[y[tr]]
            b=sy.mean(0)
            C=t.T@t
            coef=np.linalg.solve(C+np.eye(len(C))*np.trace(C)/len(t),t.T@(sy-b))
            sc[te]=(x[te]-m)@coef+b
    return sc
for task in ['one','two']:
    part=[r for r in facts if r['task']==task]
    n=len(part);ii=np.arange(n)
    y,st,g,q,order=[np.array([r[k] for r in part]) for k in ['correct','style','g','q','order']]
    assert (y[ii^1]==(y^1)).all() and (g[ii^5]==g).all()
    masklist={'morning':q==0,'afternoon':q==1}
    if task=='two':masklist.update(first=q==order,last=q!=order)
    for case in SCENARIOS:
        blob=np.load(O/f'{case}_{task}.npz')
        data={k:blob[k].astype('f8') for k in blob.files}
        assert np.allclose(data['A'],data['fixed_A'],atol=3e-5)
        assert np.array_equal(data['h_A'],data['track'][:,8]) and np.array_equal(data['h_E'],data['track'][:,7])
        meta=dict(case=case,task=task,n=n,groups=64)
        paths=list('ABDFE')+['fixed_'+k for k in 'ABDFE']
        for lex in range(2):
            z={k:v[:,lex] for k,v in data.items() if not k.startswith('h_') and k!='track'}
            true={k:v[ii,y] for k,v in z.items()};opp={k:v[ii,y^1] for k,v in z.items()}
            other={k:(v.sum(-1)-opp[k]-true[k])/6 for k,v in z.items()}
            gap={k:true[k]-opp[k] for k in z}
            mt=dict(**meta,lex=lex)
            metrics={}
            for k in paths:
                m=gap[k]
                ok=(m>0).astype('f8')
                both=ok*ok[ii^1]
                bias=np.abs(m-m[ii^1])/2
                noise=np.abs(m-m[ii^2])/2
                ce=-np.logaddexp(data[k][ii,0,y],data[k][ii,1,y])
                otheracc=(z[k].argmax(-1)==y).astype('f8')
                metrics[k]=dict(C=m,abs_bias=bias,noise=noise,selective=m-noise,acc=ok,both=both,eight=otheracc,ce=ce,word_ce=-true[k])
                for lab,mask in masklist.items():
                    metrics[k]['acc_'+lab]=ok[mask];metrics[k]['C_'+lab]=m[mask]
                summary+=ci({a:group(v) for a,v in metrics[k].items()},w,**mt,path=k)
                if k in 'ABDFE':
                    for pair in range(4):
                        take=g//16==pair
                        pairs.append(dict(mt,n=int(take.sum()),groups=16,path=k,pair=pair,**{a:v[take].mean() for a,v in metrics[k].items() if len(v)==n}))
                    if case in ('base-6000','base-15259','full-6000','full-15259'):
                        for j in range(0,n,2):
                            items.append(dict(**mt,path=k,index=j,clue=g[j],question=q[j],style=st[j],order=order[j],side0=m[j],side1=m[j+1],C=(m[j]+m[j+1])/2,bias=(m[j]-m[j+1])/2,free_ce=ce[j:j+2].mean()))
            diff={'AE':['A','E'],'AB':['A','B'],'AD':['A','D'],'DF':['D','F'],'BF':['B','F'],'FE':['F','E'],'DE':['D','E'],'BE':['B','E'],'interaction':['A','B','F','D']}
            for name,ls in list(diff.items()):
                if name in ['DE','BE']:continue
                diff['fixed_'+name]=['fixed_'+k for k in ls]
                diff['resp_'+name]=ls+['fixed_'+k for k in ls[::-1]]
            for name,ls in diff.items():
                cols={a:group(sum((1 if h%2==0 else -1)*metrics[k][a] for h,k in enumerate(ls))) for a in metrics['A']}
                summary+=ci(cols,w,**mt,path=name)
            for module in ['att','moe','all']:
                p=module+'_opp'
                for ref in ['syn','rnd','date','native']:
                    r='A' if ref=='native' else module+'_'+ref
                    cols={'gap_toward':gap[r]-gap[p],'donor_relative':opp[p]-other[p]-opp[r]+other[r],
                          'donor_logprob':opp[p]-opp[r],'orig_logprob':true[p]-true[r],
                          'donor_choice':(gap[p]<0).astype(float)-(gap[r]<0)}
                    interv+=ci({a:group(v) for a,v in cols.items()},w,**mt,module=module,reference=ref)
        states={**{'L'+str(i):data['track'][:,i] for i in range(10)},**{k:data['h_'+k] for k in 'BDF'}}
        ps={}
        for name,h in states.items():
            sc=probe(h,y,g,st)
            m=sc[ii,y]-sc[ii,y^1]
            ps[name]=dict(acc=group(sc.argmax(1)==y),binary=group(m>0),both=group((m>0)&(m[ii^1]>0)))
        for name,l,r in [('L8-L7','L8','L7'),('L8-B','L8','B'),('L8-D','L8','D'),('D-F','D','F')]:
            ps[name]={k:ps[l][k]-ps[r][k] for k in ps[l]}
        for name,cols in ps.items():probes+=ci(cols,w,**meta,path=name)
        print(task,case,flush=True)
write(L/'facts.csv',summary);write(L/'facts_switch.csv',interv);write(L/'facts_probe.csv',probes);write(L/'facts_by_pair.csv',pairs)
write(O/'facts_items.csv',items)
