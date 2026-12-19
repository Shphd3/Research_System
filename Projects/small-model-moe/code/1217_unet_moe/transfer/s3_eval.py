"""Recount SS3 at the level of a world. Pairing is done *after* aggregating the four siblings."""
from pathlib import Path
import sys,csv,os,shutil,json
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'synthetic_structure'))
from sources import ROOT,strict,verify,read,save,digest,sha,seal,check_files,np,LOG
TIMES=['x1','x2','x4','x8','x16']
def write(dest,rows):
    with dest.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def rate(row,k,x,n):
    row[k+'_num']=int(x)
    row[k+'_den']=int(n)
    if n:row[k]=x/n
def recount(tag,q,t,v):
    m=ROOT/tag/'train'/q['name']
    a=read(m/'metrics.json')
    z=read(m/'config.json')
    b=a['budget']
    assert a['sha']==q['sha'] and a['tokens']==57344 and a['step']==448
    ck=torch.load(m/'final.pt',weights_only=False,map_location='cpu')
    assert json.loads(json.dumps(ck['config'],allow_nan=False))==z and ck['step']==448 and ck['data_cursor']==448 and ck['tokens']==57344
    assert ck['history'].shape[0]==448 and np.isfinite(ck['history']).all()
    logs=np.load(m/'updates.npz')
    np.testing.assert_array_equal(ck['history'],logs['rows'])
    assert sum(logs['counts'])==57344
    assert int(z['family'])==q['family']==t['family'] and z['seed']==100000+q['family']
    assert z['reader']==t['lector'] and z['target']==t['targets'][q['cell']] and z['stream']==t['train']
    assert z['mode']==q['mode'] and z['cell']==q['cell'] and z['w']==q['w']
    pred=ck['outputs'];cell=q['cell']
    assert set(pred)==set(TIMES+['old','review'])
    p,x=v['test_plan'],v['test_raw']
    young=p>=4
    target=young&v['target'][p-4]
    seen=v['allowed'][p-4,x]
    y=v[cell][p,x]
    base=y.copy()
    base[young]=v['bases'][v['p'][p[young]-4],x[young]]
    changed=y!=base
    assert np.array_equal(changed,v['role_'+cell][p,x].astype(bool))
    sets=dict(old=~young,seen=target&seen,change=target&~seen&changed,keep=target&~seen&~changed,zero=target&~seen,
              donor=young&~target&~seen,allzero=young&~seen)
    assert int(sets['old'].sum())==8192 and int(sets['seen'].sum())==1536 and int(sets['zero'].sum())==512
    seen_id=digest(p[target],x[target],y[target],base[target],seen[target],v['test_rows'][target])
    batch=read(m/'start.json')
    assert b['total']==b['trainable'] and batch['start']==a['start']
    r=dict(archive=tag,world=q['w'],family=q['family'],sibling=q['sibling'],cell=cell,mode=q['mode'],
           seed=z['seed'],reader=t['lector'],init=a['start'],stream=z['stream'],labels=z['target'],target_hash=seen_id,
           lr=z['train']['lr'],params=b['total'],mac=b['linear_mac_executed'],hard_mac=b['linear_mac_if_sparse'],
           metric_mac=b.get('metric_mac_per_train_example',0),train_s=a['updates'],wall=a['wall'],tps=a['tokens']/a['updates'],
           old_hash=digest(ck['history'][:256]),head=b.get('fast_params',0),weights=a['sha'])
    for step,item in pred.items():
        measured=a['eval'][step]
        assert np.isfinite(item['nll']).all()
        ok=y==item['pred']
        for label,k in [('old','old'),('seen','target_seen'),('zero','target_zero'),('change','target_zero_modify'),('keep','target_zero_base')]:
            ix=sets[label]
            assert (ok&ix).sum()==measured[k+'_correct']
            assert ix.sum()==measured[k+'_n']
            if ix.any():
                assert abs(ok[ix].mean()-measured[k])<1e-8
                assert abs(item['nll'][ix].mean()-measured[k+'_nll'])<1.e-5
    for step,scope in [('old','old'),('review','old')]:
        k='pre' if step=='old' else 'old_review'
        rate(r,k,((pred[step]['pred']==y)&sets[scope]).sum(),sets[scope].sum())
    for step in TIMES+['review']:
        item=pred[step]
        for prefix in ['','hard_','base_','hard_base_','coarse_']:
            k=prefix+'pred'
            if k not in item:continue
            truth=base if prefix=='coarse_' else y
            p=item[k]
            assert p.shape==truth.shape
            for label,ix in sets.items():
                if step not in ('x16','review') and (label not in ('seen','zero','change') or prefix not in ('','hard_')):continue
                key=prefix+label+('_'+step if step!='x16' else '')
                rate(r,key,((p==truth)&ix).sum(),ix.sum())
                if ix.any() and step in ('x16','review') and prefix in ('','hard_'):
                    r[key+'_nll']=float(item[prefix+'nll'][ix].mean())
    for prefix in ['','hard_']:
        k=prefix+'pred'
        if k not in pred['x16']:continue
        for scope in ['seen','zero','change']:
            r[prefix+scope+'_auc']=np.mean([r[prefix+scope+('_'+e if e!='x16' else '')] for e in TIMES]) if sets[scope].any() else ''
        for scope,t1,t2 in [('old','old','x16'),('seen','x16','review'),('zero','x16','review'),('change','x16','review')]:
            start=sets[scope]&(pred[t1][k]==y)
            lost=start&(pred[t2][k]!=y)
            rate(r,prefix+scope+'_risk',lost.sum(),start.sum())
            if not prefix:
                tag2={'old':'old','seen':'target_seen','zero':'target_zero','change':'target_zero_modify'}[scope]
                assert start.sum()==a['eval'][t2][tag2+'_was_right'] and lost.sum()==a['eval'][t2][tag2+'_lost']
            if scope=='old':
                rate(r,prefix+'old_init',start.sum(),sets[scope].sum())
    if 'base_pred' in pred['x16']:
        o=pred['x16']
        right=(o['pred']==y)
        prev=(o['base_pred']==y)
        for scope in ['seen','change','keep']:
            ix=sets[scope]
            rate(r,scope+'_hurt',(ix&prev&~right).sum(),ix.sum())
            rate(r,scope+'_help',(ix&right&~prev).sum(),ix.sum())
    return r

def audit(tag):
    d=ROOT/'transfer'/('recount_'+tag)
    d.mkdir(parents=True)
    t=ROOT/tag
    cfg=read(t/'config.json')
    strict(['um1217_'+tag,'um1217_inputs_'+cfg['data'],'um1217_inputs_ss_reader'],d/'access.json')
    manifest=verify(tag);v=verify('inputs/'+cfg['data']);verify('inputs/ss_reader')
    assert v['kind']==cfg['kind']=='paired_transfer'
    assert sha(ROOT/'inputs'/cfg['data']/'manifest.json')==cfg['digest']
    book={q['w']:q for q in v['records']}
    recs=manifest['records']
    assert len(recs)==len(book)*len(cfg['modes'])*len(cfg['cells'])
    stash=[];old={};inits={};seen={}
    for w,t in book.items():
        with np.load(ROOT/'inputs'/cfg['data']/f'w{w}.npz') as f: data={k:f[k] for k in f.files}
        use=[q for q in recs if q['w']==w]
        assert len(set((q['cell'],q['mode']) for q in use))==len(use)==len(cfg['cells'])*len(cfg['modes'])
        for q in use:
            r=recount(tag,q,t,data)
            stash.append(r)
            for idx,key,val in [(old,(r['family'],r['mode'],r['cell'][-1]),r['old_hash']),
                      (inits,(r['family'],r['mode']),r['init']),(seen,w,r['target_hash'])]:
                assert idx.setdefault(key,val)==val
    assert len(stash)==len(recs)
    write(d/'worlds.csv',stash)
    shutil.copyfile(__file__,d/'s3_eval.py')
    seal(d,dict(source=tag,data=cfg['digest'],manifest=sha(ROOT/tag/'manifest.json'),worlds=len(book),
        count=len(stash),check='recounted all saved targets, loss and trajectory counters from each trained checkpoint'))
if __name__=='__main__':
    audit(sys.argv[1])

