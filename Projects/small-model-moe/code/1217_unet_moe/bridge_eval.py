"""Audit comparisons across frozen natural-text releases on matched training streams."""
from universal import *
import csv, math
from real_results import boot
from score import write

def collect(tags):
    counts=names=roots=tc0=None
    cols={};cells={};cost={};owner={};proof={};families={}
    for tag in tags:
        folder=ROOT/'analysis'/tag
        run=ROOT/'remote'/tag
        receipt=read(run/'execution_certificate.json')
        assert receipt['job']['state']=='SUCCEEDED'
        meta=read(folder/'manifest.json')
        check_files(folder,meta['files'])
        spec=read(folder/(tag+'.json'))
        assert spec==receipt['train_config']
        assert spec['data']=='dclm' and spec['doses']==['base']
        tc=spec['task_config']
        if tc0 is None:tc0=tc
        else:assert tc0==tc
        for obj in spec['models']:
            settings={**spec['base'],**obj}
            if settings.get('engine')=='per_layer':
                family=tuple(settings.get(k) for k in ('dim','heads','depth','experts','hidden'))+(bool(settings.get('rotary')),settings.get('router_width'),settings.get('extra_params',0))
                families.setdefault(family,[]).append(obj['label'])
        with np.load(folder/'per_document.npz') as f:
            if counts is None:
                counts=f['counts'].astype('f8')
                names=f['subsets'].tolist()
                roots=f['seeds'].tolist()
            assert np.array_equal(f['counts'],counts)
            assert f['subsets'].tolist()==names and f['seeds'].tolist()==roots
            labels=f['labels'].tolist()
            assert f['loss'].shape==(len(labels),len(roots),1,*counts.shape)
            for i,m in enumerate(labels):
                assert m not in owner,m
                cols[m]=f['loss'][i,:,0].astype('f8')
                owner[m]=tag
        for row in csv.DictReader((folder/'cells.csv').open()):
            m=row['model']
            assert owner[m]==tag and int(row['seed']) in roots and row['case']=='base'
            key=m,int(row['seed'])
            assert key not in cells
            cells[key]=row
        p=ROOT/'checks'/(tag+'_cost.csv')
        for row in csv.DictReader(p.open()):
            assert row['label'] in labels
            cost[row['label']]=row
        proof[tag]=dict(analysis=sha(folder/'manifest.json'),cost=sha(p),job=receipt['job']['name'],
                        cert=sha(run/'execution_certificate.json'),data=sha(run/'release/data.sha256'))
    assert len({x['data'] for x in proof.values()})==1
    for root in roots:
        for key in ('stream','tokens','lr_hash','steps'):
            assert len({cells[m,root][key] for m in owner})==1,(root,key)
        for group in families.values():
            assert len({cells[m,root].get('canonical_initial',cells[m,root]['initial']) for m in group})==1,(root,group)
        for group in [['p_native_aux','p_shallow_aux','pool_native','pool_shallow','skip_native','skip_shallow','p_local_native','p_local_shallow'],
                      ['a_native_aux','a_shallow_aux'],
                      ['unet_native_aux','lex_aux','fine_aux','mixed_aux','global_pool','local_full','global_full'],
                      ['gate','fast','both','local','dot','glob']]:
            assert len({cells[m,root]['initial'] for m in group if m in owner})<=1,(root,group)
    return names,roots,counts,cols,cells,cost,owner,proof,tc0


def main(dest,tags,extra=None,draws=2000):
    names,roots,n,cols,cells,cost,owner,proof,tc=collect(tags)
    assert n[names.index('all')].sum()==256*n.shape[1]
    assert np.array_equal(n[names.index('tail_first')]+n[names.index('tail_seen')],n[names.index('tail')])
    ms=list(owner); x=np.stack([cols[m] for m in ms])
    mean=x.sum(-1)/n.sum(-1)
    delta=boot(x[:,:,None,None],n,draws)[:,0,0]
    assert np.isfinite(mean).all() and np.isfinite(delta).all()
    summary=[];diffs=[]
    for i,m in enumerate(ms):
        c=[cells[m,r] for r in roots]
        assert all(int(z['params'])==int(cost[m]['params']) for z in c)
        y=mean[i,:,names.index('all')]
        np.testing.assert_allclose(y,[float(z['nll']) for z in c],atol=1e-6,rtol=1e-6)
        row=dict(model=m,tag=owner[m],params=int(c[0]['params']),active_mac=float(cost[m]['forward_selected']),full_mac=float(cost[m]['forward_full']),
                 tokens=int(c[0]['tokens']),roots=len(roots),steps=int(c[0]['steps']),max_load=max(float(z['max_load']) for z in c),
                 peak_bytes=max(float(z['peak']) for z in c))
        for f,key in [('training_seconds','train'),('elapsed','wall')]:
            row[key+'_tok_s']=sum(int(z['tokens']) for z in c)/sum(float(z[f]) for z in c)
            row[key+'_per_root']=json.dumps([float(z['tok_per_s']) if key=='train' else int(z['tokens'])/float(z[f]) for z in c])
        for b,k in enumerate(names):
            row[k]=mean[i,:,b].mean()
            row[k+'_seeds']=json.dumps(mean[i,:,b].tolist())
        summary.append(row)
    def contrast(title,left,right):
        keys=left+right
        if not set(keys)<=set(ms):return
        assert len(left)==len(right)
        coef=np.array([left.count(k)-right.count(k) for k in ms])
        v=np.tensordot(coef,mean,axes=(0,0))
        d=np.tensordot(coef,delta,axes=(0,0))
        for b,k in enumerate(names):
            lv,hv=np.quantile(d[b],[.025,.975])
            diffs.append(dict(contrast=title,bucket=k,delta=v[:,b].mean(),lo=lv,hi=hv,
                    negative=int((v[:,b]<0).sum()),n=int(n[b].sum()),per_root=json.dumps(v[:,b].tolist()),
                    plus='+'.join(left),minus='+'.join(right)))
    for i in ms:
        for j in ms:
            if i!=j:contrast(i+' - '+j,[i],[j])
    for base in ('a','p'):
        contrast('U vs '+base+' V interaction',['lex_aux',base+'_native_aux'],['unet_native_aux',base+'_shallow_aux'])
    contrast('Pool vs skip V interaction',['pool_shallow','skip_native'],['pool_native','skip_shallow'])
    contrast('Window x downsampling',['mixed_aux','global_full'],['global_pool','local_full'])
    contrast('G Q by F K', ['al_gf','al_fg'],['al_ff','p_local_shallow'])
    contrast('RoPE by local start shallow', ['rl_gg','p_shallow_aux'],['rg_shallow','p_local_shallow'])
    contrast('RoPE by local start native', ['rl_native','p_native_aux'],['rg_native','p_local_native'])
    contrast('RoPE by GF vs GG', ['rl_gf','p_local_shallow'],['rl_gg','al_gf'])
    for title,p,q in extra or []:contrast(title,p,q)
    out=ROOT/'analysis'/dest
    out.mkdir()
    write(out/'summary.csv',summary);write(out/'contrasts.csv',diffs)
    shutil.copy(HERE/'bridge_eval.py',out)
    seal(out,dict(sources=proof,groups=names,roots=roots,split=tc['split'],targets=n.sum(1).astype('i8').tolist(),
                  method='paired seed and document bootstrap, 2.5 and 97.5 percentiles, unadjusted',
                  samples=draws,sign='lower NLL is better. Subtract terms listed in minus.'))
    print(out,roots,n.sum(1))
    for v in summary:
        print(v['model'],*(round(v[k],5) for k in ['all','tail_first','tail_seen']),int(v['train_tok_s']),int(v['wall_tok_s']))
if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])

