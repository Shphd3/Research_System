"""Compare absolute topic NLL and marginal transfer on verified identical streams."""
from universal import *
import csv
from natural_score import wiki_stats, tr, write

def load_release(tag):
    f=ROOT/'analysis'/tag
    r=ROOT/'remote'/tag
    spec=read(f/(tag+'.json'))
    saved=read(r/'execution_certificate.json')
    assert saved['train_config']==spec and spec['data']=='wiki'
    receipt=read(f/'manifest.json')
    assert receipt['sha']==sha(r/'results/manifest.json')
    check_files(f,receipt['files'])
    if tag=='n4':
        assert saved['job']['name']=='pt-84y8m8xu' and saved['job']['state']=='SUSPENDED'
        q=saved['storage_recovery']
        assert q['complete']==540==q['retained']+q['recovered']
        assert q['sha']==sha(r/'results/train_checked.json') and q['code']==sha(r/'release/code.sha256')
        assert (r/'results/recovery_train_complete').is_file()
        assert saved['job']['name'] in (r/'acp_receipts/stop-after-verified.txt').read_text()
    else:
        assert saved['job']['state']=='SUCCEEDED'
    assert (r/'results/DONE').is_file()
    proof=dict(analysis=sha(f/'manifest.json'),train=sha(r/'results/manifest.json'),
               certificate=sha(r/'execution_certificate.json'),job=saved['job']['name'],
               data=sha(r/'release/data.sha256'))
    return f,spec,proof

def check_dose():
    p=ROOT/'inputs/wiki'
    meta=read(p/'manifest.json')
    for k in ['assignments.json','plans.npy','bank_index.npy']:
        assert sha(p/k)==meta['files'][k]
    pairs=read(p/'assignments.json')
    plans=np.load(p/'plans.npy')
    rows=np.load(p/'bank_index.npy')
    assert plans.shape==(9,76544)
    rare={}
    for i,plan in enumerate(plans):
        assert np.unique(plan).size==76544
        assert np.array_equal(plan[:65536],np.arange(65536))
        loci=plan[65536:]-65536
        assert loci.min()>=0
        dom=rows['domain'][loci]
        assert np.bincount(dom,minlength=9).tolist()==pairs[i]['frequencies']
        for j in range(9):
            w=(dom==j)
            if w.sum()!=256:continue
            # Same rare samples and positions, including their order.
            pos=np.where(w)[0]
            key=digest(pos,loci[w])
            assert rare.setdefault(j,key)==key
    assert len(rare)==9
    return rare

def compare(dest,tags,selected=None):
    paired=check_dose()
    names=[];values=[];proof={};cells={};fulls={};owners={};starts={};sigs={};cost={}
    for tag in tags:
        f,spec,proof[tag]=load_release(tag)
        tc=spec['task_config']
        mdefs={x['label']:x for x in spec['models']}
        with np.load(f/'per_document.npz') as a:
            if not names:
                roots=a['seeds'].tolist();strata=a['subsets'].tolist();counts=a['counts'].copy();first=tc
            assert np.array_equal(counts,a['counts']) and tc==first and strata==a['subsets'].tolist() and roots==a['seeds'].tolist()
            assert spec['worlds']==roots and spec['doses']==list(map(str,range(9)))
            assert list(mdefs)==a['labels'].tolist()
            val=a['loss']
            assert val.shape==(len(mdefs),len(roots),9,*counts.shape)
            for i,name in enumerate(mdefs):
                if selected is not None and name not in selected:continue
                assert name not in owners
                names.append(name);values.append(val[i]);owners[name]=tag
        for row in csv.DictReader((ROOT/'checks'/(tag+'_cost.csv')).open()):
            cost[tag,row['label']]=row
        for row in csv.DictReader((f/'cells.csv').open()):
            n=row['model'];s=int(row['seed']);j=int(row['case'])
            assert n in mdefs and s in roots and 0<=j<9
            if selected is not None and n not in selected:continue
            assert int(row['steps'])==2392 and int(row['tokens'])==19595264
            assert int(row['params'])==int(cost[tag,n]['params'])
            sig=(row['stream'],row['lr_hash'],row['steps'],row['tokens'])
            assert sigs.setdefault((s,j),sig)==sig
            assert (n,s,j) not in cells and owners[n]==tag
            cells[n,s,j]=row
            assert starts.setdefault((n,s),row['initial'])==row['initial']
            h={**spec['base'],**mdefs[n]}
            if h.get('engine')=='per_layer':
                fam=tuple(h.get(k) for k in ('dim','heads','depth','experts','hidden','rotary'))
                canon=row.get('canonical_initial',row['initial'])
                assert fulls.setdefault((fam,s),canon)==canon
    assert len({q['data'] for q in proof.values()})==1 and len(cells)==len(names)*len(roots)*9
    assert selected is None or set(names)==set(selected)
    assert np.array_equal(counts[strata.index('tail')],counts[strata.index('tail_first')]+counts[strata.index('tail_seen')])
    totals=np.stack(values)
    assert np.isfinite(totals).all()
    perf=[]
    for i,n in enumerate(names):
        z=[cells[n,s,j] for s in roots for j in range(9)]
        np.testing.assert_allclose(totals[i,:,:,strata.index('all')].sum(-1).ravel()/counts[strata.index('all')].sum(),
                                   [float(r['nll']) for r in z],atol=1e-6,rtol=1e-6)
        def speed(k):return sum(int(r['tokens']) for r in z)/sum(float(r[k]) for r in z)
        perf.append(dict(model=n,stage=owners[n],params=int(z[0]['params']),active_mac=float(cost[owners[n],n]['forward_selected']),
                         train_tok_s=speed('training_seconds'),wall_tok_s=speed('elapsed')))
    scores,diffs=wiki_stats(names,roots,strata,counts,totals[:,:,:,None])
    originals={}
    for tag in tags:
        for row in csv.DictReader((ROOT/'analysis'/tag/'scores.csv').open()):
            originals[tag,row['model'],row['condition'],row['bucket']]=row
    for row in scores:
        other=originals[owners[row['model']],row['model'],row['condition'],row['bucket']]
        for k in ('mean','lo','hi'):assert abs(float(row[k])-float(other[k]))<1e-10
    dest=ROOT/'analysis'/dest
    dest.mkdir()
    write(dest/'scores.csv',scores);write(dest/'paired.csv',diffs);write(dest/'cost.csv',perf)
    shutil.copyfile(__file__,dest/'bridge_wiki.py')
    seal(dest,dict(owners=owners,provenance=proof,roots=roots,condition='within nine fixed topics, with sibling material minus without',
                   counts=dict(zip(strata,counts.sum(-1).tolist())),split=first['split'],rare_order_positions_sha=paired))
    print(len(names),len(cells),len(diffs),'paired')
if __name__=='__main__':compare(sys.argv[1],sys.argv[2:])

