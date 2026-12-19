"""Recompute exact within-model functional transfer and retention from predictions.

At each time, keep the SAME branch, item, table and colour while toggling ONLY the
name of the plan (0 vs 1, 2 vs 3). Micro-average all eligible rows in each family
pair. Cross-over averages weight the two directions equally.
"""
from universal import *
import functools,collections,itertools
from score import locate,write,estimate,lost,averages

NAMES=('held','seen','flip')
@functools.lru_cache(maxsize=8)
def data(rel,dose,ep,B,pre,refresh):
    d=ROOT/rel
    rec=read(d/'manifest.json')
    truth=read(d/'truth.json')
    check_files(d,rec['files'])
    with np.load(d/'arrays.npz') as p:
        bank={k:p[k] for k in p if k.startswith(('old_','parent_','tail_'))}
        rng=np.random.default_rng([rec['seed'],1115])
        def index(n,r):return np.concatenate([np.arange(n)]+[rng.permutation(n) for _ in range(r-1)])
        x=index(rec['pre'],pre)
        y=index(rec['common'],ep)
        inputs=[np.concatenate([p['pre_'+k][x],p[dose+'_'+k][y],p['after_'+k]]) for k in ('x','y')]
        flags=np.r_[np.zeros(len(x)+len(y),int),p['rare_count']]
        bank['repeated']=bank['Hrepeated']=bank['Lrepeated']=0
        if refresh:
            from rehearse import draw
            ix,who=draw(refresh,rec['seed'],p['rare_count'],rec['common'])
            for ar,z in zip(inputs,['x','y']):
                ar[len(x)+len(y)+ix]=p[dose+'_'+z][who]
                valid=p['rare_count']==1
                assert np.array_equal(ar[len(x)+len(y):][valid],p['after_'+z][valid])
            if 'pairs' in truth:
                from pair_words import decode
                bp=decode(p[dose+'_x'][who],np.asarray(truth['pairs']))
            else:
                plan=np.full(rec['vocab'],-1)
                plan[truth['words']]=np.arange(13)
                bp=plan[p[dose+'_x'][who,43]]
            assert (bp>=0).all() and (bp<9).all()
            bank['repeated']=len(who)
            for l in ['H','L']:
                which=(bp-1)%4//2
                group=(0 if l==dose else 1)
                bank[l+'repeated']=int(np.sum((bp>0)&(which==group)))
        sig=digest(*inputs)
        shared=digest(p['after_x'],p['after_y'])
    bank['classe']=np.asarray(truth['by_source'])[bank['tail_raw']-55]
    # Compare changed names, verify the rest of each problem bit for bit.
    for k in ('tail','parent'):
        m=len(bank[k+'_plan'])//(4 if k=='tail' else 8)
        ids=np.arange(len(bank[k+'_x']))
        twin=(ids//m^1)*m+ids%m
        bank[k+'_other']=twin
        x0=bank[k+'_x']
        if 'square' in truth:bank['square']=int(truth['per_alias'])
        changed=2 if 'pairs' in truth or ('square' in truth and k=='parent') else 1
        assert np.all(np.sum(x0!=x0[twin],1)==changed)
        assert np.array_equal(x0[:,:43],x0[twin,:43])
        if changed==2:assert (x0[:,44]!=x0[twin,44]).all()
        if k=='tail' and 'square' in truth:
            assert np.all((x0[:,43:]!=x0[twin,43:]).mean(axis=0)==.5)
            shift=ids^bank['square']
            assert (x0[:,43:]!=x0[shift,43:]).all()
            assert np.array_equal(x0[:,:43],x0[shift,:43])
            assert np.array_equal(bank['tail_y'],bank['tail_y'][shift])
        else:assert (x0[:,43]!=x0[twin,43]).all()
        assert (bank[k+'_y']!=bank[k+'_y'][twin]).all()
        assert (bank[k+'_raw']==bank[k+'_raw'][twin]).all()
        assert np.array_equal((bank[k+'_plan']-1)%4,ids//m%4)
    return bank,sig,shared,np.cumsum(flags.reshape(-1,B).sum(1)),len(x)//B,(len(x)+len(y))//B,rec['joint']//B,sha(d/'manifest.json')

def measure(path,t,panel,tick,bank):
    y=bank[panel+'_y']
    with np.load(path/(panel+'_'+str(t)+'.npz')) as raw:
        vals,ok,pairs=estimate(path,raw['pred'],raw['gold'],raw['nll'],y)
        nll=raw['nll'].astype(float)
    for k,v in vals.items():assert np.isclose(v,tick[panel][k],atol=3e-6)
    return vals,ok,pairs,nll

def condition(bank,k,f):
    return ((bank[k+'_plan']-1)%4)//2==f

def stratum(bank,k,f,both,ok,nll):
    ids=np.arange(len(ok))
    ww=condition(bank,k,f)
    alt=bank[k+'_other']
    hit=ok&ok[alt]
    keep=ww&(ids<alt)
    assert np.array_equal(ww,ww[alt])
    out=dict(policy=hit[keep].mean(),n=int(keep.sum()),acc=ok[ww].mean(),nll=nll[ww].mean())
    # The mean of passing both answers (change branch) and (change item).
    assert np.array_equal(ww,ww[ids^8]) and np.array_equal(ww,ww[ids^1])
    for title,bit in [('branch',8),('item',1)]:
        out[title]=(ok&ok[ids^bit])[ww].mean()
    out['paired']=(out['branch']+out['item'])/2
    if k=='tail':
        for j,name in enumerate(NAMES):
            mask=ww&(bank['classe']==j)
            assert np.array_equal(mask,mask[alt])
            z=mask&(ids<alt)
            out[name]=hit[z].mean()
            if 'square' in bank:
                m=bank['square']
                unique=z&((ids&m)==0)
                assert unique.sum()*2==z.sum()
                out[name+'_four']=(hit&hit[ids^m])[unique].mean()
                out[name+'_four_n']=int(unique.sum())
            out[name+'_count']=int(z.sum())
            out[name+'_ok']=int(hit[z].sum())
            out[name+'_acc']=ok[mask].mean()
            out[name+'_nll']=nll[mask].mean()
    return out

def result(path):
    c=read(path/'config.json');st=read(path/'start.json')
    pre=c['task_config'].get('foundation',2)
    t=c['task_config']
    bank,sig,post,counts,start,a,joint,asset=data(c['data'],c['dose'],c['epochs'],c['batch'],pre,c.get('refresh',0))
    b=a+joint;n=len(counts);step=joint//8
    assert st['steps']==n and st['budget']==n*c['batch']
    assert asset==c['asset_hash'] and st['stream']==sig and st['post']==post
    assert counts[a-1]==0 and counts[b-1]==counts[-1]==1024
    with np.load(path/'updates.npz') as v:
        assert np.array_equal(v['tail_count'],counts[st.get('cursor',0):]) and np.isfinite(v['rows']).all()
        assert np.all(v['count']==c['batch'])
        from terms import check_steps
        verified=check_steps(c,v['rows'])
        off=st.get('cursor',0)
        assert off in (0,a)
        avg=verified[a-off:b-off].mean(0)
        depth=c['arch']['depth'] if c['arch'].get('engine')=='per_layer' else 1
        assert np.isfinite(avg).all() and np.allclose(avg.reshape(depth,-1).sum(-1),1)
        schedule=digest(v['lr'])
    metrics=read(path/'metrics.json')
    curve=read(path/'curve.json')
    assert metrics['info']==st and curve==metrics['evals']
    key=dict(world=c['world'],label=c['label'],dose=c['dose'])
    summary=dict(**key,rehearsed=bank['repeated'],additional_H=bank['Hrepeated'],additional_L=bank['Lrepeated'],params=st['params'],trainable=st['trainable'],start=st['initial'],stem=st['stem'],base=st['backbone'],
                 stream=sig,post=post,rate=schedule,steps=n,targets=st['budget'],inputs=st['budget']*c['arch']['span'],
                 seconds=metrics['seconds'],peak=metrics['peak'],load=avg.max(),gpu=st['gpu'])
    observations=[]
    history={}; items={}
    for tick in curve:
        i=tick['step']
        assert tick['tail_seen']==counts[i-1] and tick['tokens']==i*c['batch']
        for k in ['old','parent','tail']:
            if k not in tick:continue
            vals,ok,pairs,nll=measure(path,i,k,tick,bank)
            history[i,k]=vals
            if i in [a,b,n]:items[i,k]=(ok,pairs)
            if k=='old':
                observations.append(dict(**key,step=i,targets=i*c['batch'],cell=int(counts[i-1]//32),panel=k,family=-1,level='all',**vals))
                continue
            for f in (0,1):
                z=stratum(bank,k,f,pairs,ok,nll)
                level='H' if (f==0)==(c['dose']=='H') else 'L'
                history[i,k,level]=z
                observations.append(dict(**key,step=i,targets=i*c['batch'],cell=int(counts[i-1]//32),panel=k,family=f,level=level,**z))
    assert all(counts[i-1]==128*p for p,i in enumerate(range(a,b+1,step)))
    def cols(prefix,vals):
        summary.update((prefix+'_'+k,v) for k,v in vals.items())
    summary.update(base_old=history[start,'old']['paired'])
    for clock,ix in [('pre',a),('joint',b),('late',n)]:
        for panel in ('old','parent','tail'):
            cols(clock+'_'+panel,history[ix,panel])
    for panel in ('old','parent','tail'):
        for k,what in enumerate(('itemwise','paired')):
            z=[items[i,panel][k] for i in (a,b,n)]
            cols(panel+'_'+what,lost(*z))
            cols(panel+'_'+what+'_after',lost(z[1],z[2],z[2]))
    for level in ['H','L']:
        for name,ix in [('pre',a),('joint',b),('late',n)]:
            for k in ['parent','tail']:
                cols(level+'_'+name+'_'+k,history[ix,k,level])
        f=int((level=='H')!=(c['dose']=='H'))
        for k in ['parent','tail']:
            ids=np.arange(len(bank[k+'_plan']))
            mask=condition(bank,k,f)&(ids<bank[k+'_other'])
            hits=[(q&q[bank[k+'_other']])[mask] for q in [items[i,k][0] for i in (a,b,n)]]
            cols(level+'_'+k+'_policy',lost(*hits))
            cols(level+'_'+k+'_policy_after',lost(hits[1],hits[2],hits[2]))
        mean=averages([history[i,'tail',level] for i in range(a+step,b+1,step)])
        cols(level+'_auc',mean)
        for k in (*NAMES,'policy','paired','nll'):
            summary[level+'_gain_'+k]=mean[k]-history[a,'tail',level][k]
    for k in list(summary):
        if k.startswith('H_') and summary[k] is not None and summary['L_'+k[2:]] is not None:
            summary['lift_'+k[2:]]=summary[k]-summary['L_'+k[2:]]
    return summary,observations

def average_doses(rows):
    first={}
    for r in rows:
        key=(r['world'],r['label'])
        first.setdefault(key,{})[r['dose']]=r
    for (w,label),v in first.items():
        if len(v)!=2:continue
        a,b=v['H'],v['L']
        assert a['post']==b['post'] and a['stream']!=b['stream']
        # A matched counterbalance: the *same* family pair in H and L is
        # exposed to different amounts of shared evidence.
        q=averages([a,b])
        q.update(world=w,label=label)
        for stem in ('auc_held','auc_seen','auc_flip','auc_policy','auc_paired','late_tail_held','late_tail_flip'):
            for f in (0,1):
                high,low=(a,b) if f==0 else (b,a)
                q[f'family{f}_'+stem]=high['H_'+stem]-low['L_'+stem]
            assert abs(q['lift_'+stem]-.5*(q['family0_'+stem]+q['family1_'+stem]))<1e-9
        q['min_orig']=min(r['base_old'] for r in v.values())
        q['min_before']=min(r['H_pre_parent_policy'] for r in v.values())
        q['min_retained']=min(r['H_late_parent_policy'] for r in v.values())
        q['min_review']=min(r['late_old_paired'] for r in v.values())
        q['old_ok']=int(min(q[f] for f in ['min_orig','min_before','min_review','min_retained'])>=.9)
        yield q

def check(tag,partial=False):
    p=locate(tag)
    if not partial:assert (p/'DONE').is_file()
    rows=[];seq=[];streams={};starts={};origin={}
    for d in sorted((p/'train').glob('*/metrics.json')):
        r,obs=result(d.parent)
        rows.append(r);seq+=obs
        w=r['world'];dose=r['dose']
        c=read(d.parent/'config.json')
        assert streams.setdefault((w,dose,c.get('refresh',0)),r['stream'])==r['stream']
        if 'fork' in c:
            initial=read(d.parent/'start.json')['prior'] if ('refine' in c or 'context_gain' in c) else r['start']
            assert starts.setdefault((w,dose,c['fork']['source']),initial)==initial
            if not c['fork']['scales'] and not c.get('refresh') and 'teacher' not in c:assert read(d.parent/'replay.json')['exact']
        else:
            assert starts.setdefault((w,r['label']),r['start'])==r['start']
            spec=c['arch']
            dims=tuple(spec.get(k) for k in ('dim','heads','depth'))
            if spec.get('engine')=='per_layer':dims+=('per_layer',bool(spec.get('rotary')))
            assert origin.setdefault((w,dims),r['stem'])==r['stem']
    groups=list(average_doses(rows))
    if not partial:
        assert len(groups)*2==len(rows)
        out=ROOT/'analysis'/tag;out.mkdir(parents=True)
        for key,z in [('arms',rows),('curves',seq),('worlds',groups)]:write(out/(key+'.csv'),z)
        for k in ['book_score.py','score.py']:shutil.copy(HERE/k,out)
        seal(out,dict(stage=tag,models=len(rows),source=str(p),score='exact paired plan accuracy, equal weight cross-over'))
    return groups

COLS='min_orig H_pre_parent_policy H_auc_held L_auc_held H_joint_tail_held H_joint_tail_flip H_joint_tail_seen H_joint_parent_policy H_late_parent_policy H_late_tail_held H_late_tail_flip'.split()

def show(rows,columns=COLS):
    print('world label',' '.join(columns))
    for r in rows:print(r['world'],r['label'],*['%.1f'%(r[k]*100) if k in r else '-' for k in columns])

if __name__=='__main__':
    for tag in sys.argv[1:]:show(check(tag.strip('+'),tag.startswith('+')))

