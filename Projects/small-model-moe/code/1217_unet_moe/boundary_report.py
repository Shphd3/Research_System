"""Evaluate DEVelopment-only learned corrections to the frozen expert router."""
from universal import *
from probe_audit import BUCKETS,compare,write
from text_verify import masks
from accept_release import certificate

def main(stage):
    m=ROOT/'remote'/stage
    t=m/'results'
    cert=certificate(stage)
    if not (t/'manifest.json').exists():seal(t,dict(id=stage,measures='frozen boundary intervention',job=cert['job']['name']))
    check_files(t,read(t/'manifest.json')['files'])
    cfg=cert['train_config']
    method='native margin token linear cluster cluster_wrong fine common additive nested'.split()
    contrasts=[(k,'native') for k in method[1:]]+[(a,b) for a in ['cluster','linear','common','additive','nested']
                for b in ['margin','token','cluster_wrong']]+[('cluster','linear'),('nested','additive')]
    names=['ph_heads','ph_heads_gg']
    data=np.full((2,2,2,len(method),len(BUCKETS),2048),np.nan)
    src=ROOT/'inputs/dclm'
    text=np.load(src/'eval.npy')[1024:3072]
    known=masks(text,np.load(src/'groups.npy'))
    counts=np.stack([known[b].sum(1) for b in BUCKETS])
    report=[]
    for model in cfg['models']:
        d=t/'measure'/model['label']
        info=read(d/'done.json')
        assert info['eval']==digest(text)
        i=names.index(model['lm'])
        j=cfg['worlds'].index(model['root_seed'])
        with np.load(d/'observed.npz') as a:
            np.testing.assert_array_equal(a['token'],text[:,:-1].ravel())
            np.testing.assert_array_equal(a['target'],text[:,1:].ravel())
            losses,native=a['losses'],a['native']
            assert len(native)==524288 and losses.shape==(len(native),6)
            idx=np.arange(len(native))
            baseline=losses[idx,native]
            assert np.isfinite(losses).all() and np.abs(a['original']-baseline).mean()<.001
        with np.load(ROOT/model['root']/'tail_2048.npz') as f:
            assert np.abs(f['loss'][1024:3072].ravel()-baseline).mean()<.001
        for h,sd in enumerate(cfg['dict_seeds']):
            leaf=d/f's{sd}'
            with np.load(leaf/'routes.npz') as routes,np.load(leaf/'predictions.npz') as pred:
                assert set(routes.files)==set(method)|{'eligible','second'}
                np.testing.assert_array_equal(routes['native'],native)
                eligible,swap=routes['eligible'],routes['second']
                for k,mode in enumerate(method):
                    choice=routes[mode]
                    if mode!='native':
                        assert np.isfinite(pred[mode]).all()
                        np.testing.assert_array_equal(choice,np.where(eligible&(pred[mode]<0),swap,native))
                    loss=losses[idx,choice]
                    changed=choice!=native
                    for bi,b in enumerate(BUCKETS):
                        mask=known[b]
                        use=changed&mask.ravel()
                        data[i,j,h,k,bi]=(loss.reshape(mask.shape)*mask).sum(1,dtype=np.float64)
                        report.append(dict(model=names[i],lm_seed=model['root_seed'],sae_seed=sd,method=mode,bucket=b,
                            eligible=int(eligible[mask.ravel()].sum()),positions=int(mask.sum()),changed=int(use.sum()),
                            lower=int((loss[use]<baseline[use]).sum()),higher=int((loss[use]>baseline[use]).sum()),
                            delta_sum=float((loss[use]-baseline[use]).sum(dtype='f8'))))
    assert np.isfinite(data).all()
    table,deltas=compare(names,counts,data,method,contrasts)
    p=ROOT/'analysis'/stage
    p.mkdir()
    write(p/'by_seed.csv',report);write(p/'summary.csv',table);write(p/'paired.csv',deltas)
    np.savez_compressed(p/'article_sums.npz',sums=data,counts=counts,methods=method,models=names,buckets=BUCKETS)
    for script in [HERE/'boundary_report.py',HERE/'probe_audit.py']:shutil.copy(script,p/script.name)
    seal(p,dict(job=cert['job']['name'],inputs=sha(t/'manifest.json'),certificate=sha(m/'execution_certificate.json')))
    for z in deltas:
        if z['model']=='ph_heads' and z['bucket']=='all' and z['ref']=='native':
            print(z['method'],*[round(float(z[k]),6) for k in ['delta','lo','hi']])
if __name__=='__main__':main(sys.argv[1])

