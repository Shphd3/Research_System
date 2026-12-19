"""Group-level duplicate checks, controlled task and evidence summaries."""
from cases import *
from collections import defaultdict
def read(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def groups(rows,keys):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys.split())].append(r)
    return d
def mean(q,x):return float(np.mean([float(r[x]) for r in q]))
def town_summary():
    rows=read(OUT/'town.csv')
    out=[]
    for (b,name,c,g,t),q in groups(rows,'block name ctrl group template').items():
        o=dict(block=b,name=name,ctrl=c,group=g,template=t)
        for k in ['start_loss','start_acc','delta','acc','lost','gained','correct_delta']:
            o[k]=mean(q,k)
        o.update(harmed_worlds=sum(mean(z,'delta')>0 for z in groups(q,'seed').values()))
        out.append(o)
    write(OUT/'town_summary.csv',out)
    tbl=[]
    for (seed,b,d,n),q in groups(read(OUT/'transfer.csv'),'seed block mode norm').items():
        def avg(f,n):return sum(float(x[f])*float(x[n])for x in q)/sum(float(x[n]) for x in q)
        assert sum(int(x['nexc'])for x in q)==42
        tbl.append(dict(seed=seed,block=b,mode=d,norm=n,src=mean(q,'src'),ordinary=avg('ordinary','nreg'),exception=avg('exception','nexc'),harmed=sum(int(x['n_harmed'])for x in q),helped=sum(int(x['n_helped'])for x in q)))
    write(OUT/'transfer_summary.csv',tbl)
def qa():
    info=read(RUN/'qa_targets.csv')
    data=np.load(RUN/'qa.npz');z=data['values'];tags=data['tags']
    assert z.shape in [(57,2144,3),(75,2144,3)]
    out=[];pairs=[];matrix=[]
    for split in ['all','common_eval','tail_eval']:
        for kind in ['qa','copy']:
            q=[dict(i=i,**r) for i,r in enumerate(info)if r['task']==kind and split in ('all',r['split'])]
            pairs=groups(q,'group')
            assert all(len(v)==8 for v in pairs.values())
            idx=np.array([[r['i']for r in sorted(v,key=lambda r:(r['fact'],r['switch'],r['order']))]for v in pairs.values()])
            a=z[:,idx].reshape(len(z),len(pairs),2,2,2,3)
            def summarise(part):
                ce=part[...,0].mean((2,3,4))
                ex=part[...,1].min((3,4))
                return ce,ex
            ce,ex=summarise(a)
            metrics=np.stack([ce,ex.mean(2),a[...,1].mean((2,3,4)),a[:,:,:,0,:,0].mean((2,3)),a[:,:,:,1,:,0].mean((2,3)),a[:,:,:,0,:,1].min(-1).mean(2),a[:,:,:,1,:,1].min(-1).mean(2),a[...,2].mean((2,3,4)),a[:,:,:,:,0,0].mean((2,3)),a[:,:,:,:,1,0].mean((2,3))],axis=-1)
            for key in dict.fromkeys(tags[:,0]):
                ii=np.flatnonzero(tags[:,0]==key)
                i=ii[0]
                assert tags[i,1] in ('none','delete')
                comps=[('delete',[i],[0])]
                if len(ii)>1:
                    rand=ii[tags[ii,1]=='rand'];scale=ii[tags[ii,1]=='scale']
                    assert len(rand)==8 and len(scale)==1
                    comps.extend([('rand_mean',rand,[0]),('scale',scale,[0]),('delete_minus_rand',[i],rand),('delete_minus_scale',[i],scale)])
                if key!='base' and key[1:]!='RND':
                    comps+=[('delete_minus_RND',[i],[np.flatnonzero(tags[:,0]==key[0]+'RND')[0]])]
                for ctrl,ia,ib in comps:
                    y=metrics[ia].mean(0);diff=y-metrics[ib].mean(0)
                    o=dict(split=split,task=kind,name=key,contrast=ctrl,pairs=len(pairs),facts=2*len(pairs),base_ce=ce[0].mean(),ce=y[:,0].mean(),base_correct=ex[0].sum(),correct=ex[ia].sum((1,2)).mean(),lost=(ex[ia]<ex[0]).sum((1,2)).mean(),gained=(ex[ia]>ex[0]).sum((1,2)).mean())
                    for j,name in enumerate(['delta','delta_exact','delta_single','original','swapped','original_exact','swapped_exact','first_nll','order0','order1']):
                        v=diff[:,j];w=1.96*v.std(ddof=1)/np.sqrt(len(v))
                        o[name]=v.mean();o[name+'_lo']=v.mean()-w;o[name+'_hi']=v.mean()+w
                    out.append(o)
                    if split=='all' and ctrl=='delete':
                        for h,((pair,),v) in enumerate(pairs.items()):
                            matrix.append(dict(pair=pair,task=kind,split=v[0]['split'],relation=v[0]['relation'],name=key,delta=diff[h,0],base=ex[0,h].sum(),retained=ex[i,h].sum()))
    write(OUT/'qa.csv',out);write(OUT/'qa_groups.csv',matrix)
if __name__=='__main__':
    town_summary()
    if (RUN/'qa_targets.csv').exists():qa()
