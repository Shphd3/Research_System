"""Re-express fixed A8 rows against a common precision baseline. Original records are never altered."""
from util import ROOT,HERE,sha,json,np,seal,shutil
from real_results import verify,dump
import csv


def main():
    q=ROOT/'a8replay'
    p=ROOT/'a8prep_b32'
    a=ROOT/'a8'
    base=verify(a)
    assert sha(q/'manifest.json')==base['results'] and sha(p/'manifest.json')==base['source']
    meta=verify(q)
    verify(p)
    original={(r['group'],r['method']):float(r['recovered']) for r in csv.DictReader(open(a/'scores.csv'))}
    rows=np.load(p/'rows.npz')
    groups={'all':np.ones(len(rows['doc']),bool),'first':rows['fresh']&rows['low']}
    data={k:np.load(q/(k+'.npz'))['loss'] for k in meta['labels']}
    stats=[]
    err=[]
    for group,mask in groups.items():
        x={k:v[mask].mean() for k,v in data.items()}
        for method in meta['labels']:
            old=(x['donor']-x[method])/(x['donor']-x['recipient'])
            assert abs(old-original[group,method])<1e-8
            now=(x['donorfp32']-x[method])/(x['donorfp32']-x['axisfull'])
            stats.append(dict(group=group,method=method,original=old,recalculated=now,difference_pp=(now-old)*100.))
        for raw,projected in [('recipient','axisfull'),('donor','donorfp32')]:
            def read(k):
                v=np.load(p/(k+'.npz'))
                z=np.zeros((int(mask.sum()),32,4),np.float32)
                np.put_along_axis(z,v['indices'][mask],v['weights'][mask],axis=-1)
                return z
            m,n=read(raw),read(projected)
            flipped=np.any((m>0)!=(n>0),axis=-1)
            diff=data[projected][mask]-data[raw][mask]
            err.append(dict(group=group,raw=raw,projected=projected,samples=len(diff),
                groups_changed=int(flipped.sum()),group_count=flipped.size,
                sample_count_changed=int(flipped.any(1).sum()),selection_unchanged=float(1.-flipped.mean()),
                weight_max_abs=float(abs(m-n).max()),mean_abs_nll=abs(diff).mean(),
                mean_signed_nll=diff.mean(),max_abs_nll=abs(diff).max()))
    out=ROOT/'a8precision'
    out.mkdir()
    dump(out/'sensitivity.csv',stats)
    dump(out/'errors.csv',err)
    shutil.copy(HERE/'repair_precision.py',out)
    seal(out,dict(source=sha(a/'manifest.json'),denominator='donorfp32 minus axisfull'))


if __name__=='__main__':main()

