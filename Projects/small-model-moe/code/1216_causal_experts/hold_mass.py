"""A14. Retain subgroup rankings and undo only some of the expert's shift in unseen mass."""
import sys,json,shutil
from util import ROOT,save,seal,np,sha
from real_results import verify,dump
from allocation_fit import logistic

def score(path,keys):
    arr=np.load(path,mmap_mode='r')
    assert arr.shape==(4096,256,len(keys)) and np.isfinite(arr).all()
    get=lambda k:np.array(arr[...,keys.index(k)],dtype='float64')
    old=(get('base_fresh').astype('float32')*get('vocab').astype('float32')).astype('float64')
    new=get('posterior_fresh')
    assert (np.abs(new-get('vocab')*get('corrected_fresh'))<2.e-7).all()
    assert np.all((new>0)&(old>0))
    before=logistic(old)
    after=logistic(new)
    novel=get('fresh').astype(bool)
    low=get('low').astype(bool)
    total=get('loss')
    groups={'all':novel|~novel,'new':novel,'seen':~novel,'tail':low,'tail_new':low&novel,
            'tail_seen':low&~novel,'common_new':novel&~low,'common_seen':~novel&~low}
    rows=[]
    for lam in (0.,.25,.5,1.,1.5,-.5):
        d=lam*(before-after)
        log_z=np.logaddexp(0.,after+d)-np.logaddexp(0.,after)
        shift=log_z-d*novel
        if lam==1.:
            assert np.max(np.abs(1/(1+np.exp(-(after+d)))-old))<1.e-5
        assert (total+shift>=-1.e-5).all()
        if np.all(get('base_fresh')==get('corrected_fresh')):
            assert np.max(abs(shift))==0.
        for name,sl in [('devA',slice(None,2048)),('devB',slice(2048,None))]:
            r=dict(model=path.stem,split=name,scale=lam,mean_shift=d[sl].mean(),
                   sd_shift=d[sl].std(),more=(d[sl]>0).mean())
            for k,m in groups.items():
                r[k+'_n']=int(m[sl].sum())
                r[k]=float((total+shift)[sl][m[sl]].mean())
                r[k+'_change']=float(shift[sl][m[sl]].mean())
            r['pass']=int(lam!=0 and r['all_change']<=0 and r['tail_change']<0 and
                     r['tail_new_change']<0 and r['tail_seen_change']<=.01)
            rows.append(r)
    return rows


def run(tag):
    data=ROOT/tag
    info=verify(data)
    results=[]
    for v in json.loads((data/'models.json').read_text()):
        results.extend(score(data/v['file'],info['columns']))
    assert len(results)==12*9 and len({r['tail_new_n'] for r in results if r['split']=='devB'})==1
    dest=ROOT/'a14'
    dest.mkdir()
    for f in [__file__,data/'models.json']:shutil.copy(f,dest)
    dump(dest/'retain.csv',results)
    seal(dest,dict(capture=sha(data/'manifest.json'),rule='undo between-group log odds shift only'))
if __name__=='__main__':run(sys.argv[1])

