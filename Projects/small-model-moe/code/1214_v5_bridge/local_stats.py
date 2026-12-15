"""Separate head-local Jacobians, the logit objective and focal-versus-whole first-token losses."""
from statistics_bridge import *
def table(p):return list(csv.DictReader(open(p)))
def vec(r,key):return np.array([float(z[key]) for z in r])
def weights(rows,scale=P):
    a=np.array([scale[REL.index(x['relation'])]/40 for x in rows])
    assert np.isclose(a.sum(),1)
    return a
def ci(row,n,vals,maps):
    row[n]=np.mean(vals);row[n+'_lo'],row[n+'_hi']=np.quantile(maps@vals,[.025,.975])
def resample(r):
    idx={x['group'] for x in r};mat=[]
    for rel in REL:
        g=sorted({x['group'] for x in r if x['relation']==rel})
        if not g:continue
        select=np.array([[float(y['group']==s) for y in r] for s in g]);select/=select.sum(1,keepdims=True)
        boot=np.random.default_rng(762+REL.index(rel)).multinomial(len(g),np.ones(len(g))/len(g),2000)
        mat.append(boot@select)
    return sum(mat)/len(idx)
def run(d):
    lrows=[];ratios=[];replay=[];masks=[];pairs=[]
    for f in sorted((WORK/'local1').glob('*/*/local.csv'))+sorted((WORK/'local2').glob('*/*/local.csv')):
        model=f.parent.parent.name;layer=int(f.parent.name[1:])
        p=WORK/'static2'/model/f'L{layer}'
        r=table(f)
        assert len(r)==160
        base=read(p.parent/'rows.jsonl')[288:448];assert [int(x['line']) for x in r]==[x['line'] for x in base]
        w=weights(r)
        idx=json.load(open(p/'margin_index.json'));M=np.load(p/'margin.npz')
        meta=dict(model=model,layer=layer)
        for b in 'QKV':
            g=vec(r,b+'_whole')
            true=M[b].diagonal()[[idx.index(t) for t in range(288,448)]]
            err=np.linalg.norm(g-true)/np.linalg.norm(true)
            for ref in ['qa','copy']:
                for kind,den in [('local','mag'),('read','two'),('whole','whole')]:
                    rho=w@vec(r,b+'_'+ref+'_'+kind)/(w@vec(r,b+'_'+den))
                    ratios.append(dict(**meta,block=b,ref=ref,measure=kind,project=w@vec(r,b+'_'+ref+'_'+kind),total=w@vec(r,b+'_'+den),kappa=rho,
                        dot=w@vec(r,b+'_dot')/(w@g),energy=w@vec(r,b+'_two')/(w@g),rel_replay_err=err))
        for group in ['all']+REL:
            rs=[x for x in r if group in ('all',x['relation'])]
            mat=resample(rs)
            roll=dict(**meta,relation=group,rows=len(rs))
            for k in ('m','mpos','pa','pb','mass','softpair','v','dm'):ci(roll,k,vec(rs,k),mat)
            ci(roll,'mass2',vec(rs,'pa')+vec(rs,'pb'),mat)
            lrows.append(roll)
            for t in ('native','full','two','spans','remove','random'):
                ce=vec(rs,t+'_nll');gap=vec(rs,t+'_gap')
                a=ce-vec(rs,'native_nll')
                z=dict(**meta,relation=group,condition=t,rows=len(rs),preferred=int((gap>0).sum()),avg=ce.mean(),binary=np.logaddexp(0.,-gap).mean(),
                     pair_logmass=(np.logaddexp(0.,-gap)-ce).mean())
                ci(z,'delta',a,mat)
                replay.append(z)
        file=WORK/'masks1'/model/f'L{layer}'/'mask.csv'
        if not file.exists():continue
        a=table(file)
        assert len(a)==320 and [int(u['line']) for u in a[::2]]==[int(u['line']) for u in r]
        dm=(vec(a[::2],'up_gap')-vec(a[::2],'down_gap'))/.1
        checks=dict(grad_corr=np.corrcoef(dm,vec(r,'dm'))[0,1],dm_meanerr=np.mean(abs(dm-vec(r,'dm'))))
        for key in ['native','gold']:
            x=vec(a[::2],key+'_nll')-vec(r,('full' if key=='native' else 'two')+'_nll')
            assert abs(x).mean()<(.05 if model=='qwen8' else .0002),np.max(abs(x))
        for subset in ['all','both_literal']:
            sel=[z for z in a if subset=='all' or z['both_literal']=='True']
            for t in ['native','gold','each','pooled','random']:
                names=[t+str(x) for x in range(3)] if t=='random' else [t]
                def col(tag):return np.stack([vec(sel,u+'_'+tag) for u in names])
                orig=np.s_[...,::2];swap=np.s_[...,1::2]
                mask=col('gap')>0
                assert all(y['fact']==x['fact'] for y,x in zip(sel[::4],sel[2::4]))
                hits=mask.reshape(len(names),-1,4).all(2).sum(1)
                win=col('nll')-vec(sel,'native_nll')
                z=dict(**meta,condition=t,subset=subset,rows=len(sel)//2,facts=len(sel)//4,loss=col('nll')[orig].mean(),
                       pair_CE=col('pair_nll')[orig].mean(),cond_CE=np.logaddexp(0.,-col('gap')[orig]).mean(),top1=col('top')[orig].mean(),
                       switch_pref=mask[swap].mean(),original_pref=mask[orig].mean(),strict_facts=hits.mean(),
                       both_hits=col('both')[orig].mean() if t!='native' else '',**checks)
                mat=resample(sel[::2])
                ci(z,'delta',win[orig].mean(0),mat)
                masks.append(z)
            if subset=='all':
                for m in a:
                    x={k:m[k] for k in ('model','layer','relation','line','swap','fact','group','order')}
                    for u in ['native','gold','each','pooled']:
                        for key in ['nll','gap','pair_nll']:x[u+'_'+key]=float(m[u+'_'+key])
                    pairs.append(x)
    for tab,fn in [(lrows,'heads'),(ratios,'geometry'),(replay,'restriction'),(masks,'masks'),(pairs,'panel_scores')]:
        if tab:fcsv(d/(fn+'.csv'),tab)
    print('heads',len(lrows),'Jacobian',len(ratios),'restrictions',len(replay),'masks',len(masks))
if __name__=='__main__':
    out=WORK/sys.argv[1];out.mkdir()
    run(out)
