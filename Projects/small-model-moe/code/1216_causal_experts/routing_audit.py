"""Fixed-weight interventions replace only the vocabulary vs. address prior."""
from util import *
import sys
from real_results import Measures,dump

def exchanged(z,groups):
    # Exchange the whole gate vector across the two document halves.
    # Keep each recipient's conditional mixture within the address branch fixed.
    # For 1 address this transfers the entire route. Never exchange target likelihoods.
    base=np.exp(-z['base_loss'].astype(np.float64))
    mem=z['memory_y'].astype(np.float64)
    p=z['public'].astype(np.float64);q=z['memory_prior'].astype(np.float64)
    assert np.allclose(p+q,1.,atol=1e-6)
    assert len(p)%2==0
    def nll(g0,g1):
        return -np.log(g0.clip(min=1.e-35)*base+g1.clip(min=1.e-35)*mem)
    raw=nll(p,q)
    expected=z['raw_loss']
    w=np.exp(-1.)
    fixed=nll(p/(p+w*q),w*q/(p+w*q))
    err1=np.abs(raw-expected)
    err2=np.abs(fixed-z['fixed_loss'])
    assert err1.mean()<1.e-5 and err2.mean()<1.e-5
    assert (mem[groups['new']]==0).all()
    half=len(p)//2
    swap=nll(np.roll(p,half,axis=0),np.roll(q,half,axis=0))
    posterior=1.-z['responsibility'].astype(np.float64)
    assert np.max(np.abs(posterior[groups['new']]))<1.e-5
    r=[]
    for group,m in groups.items():
        if not m.any():continue
        r.append(dict(group=group,n=int(m.sum()),base=float(z['base_loss'][m].mean(dtype='f8')),
           prior=q[m].mean(),post=posterior[m].mean(),
           weight_with_fix=(w*q[m]/(p[m]+w*q[m])).mean(),original=raw[m].mean(),exchanged=swap[m].mean(),
           increase=(swap[m]-raw[m]).mean(),delta_fixed=(fixed[m]-raw[m]).mean(),
           raw_gap=err1[m].max(),fixed_gap=err2[m].max(),supported_fraction=(mem[m]>0).mean(),
           average_target_prob=mem[m].mean()))
    return r

def run(stage):
    folder=ROOT/'remote'/stage/'results/eval'
    manifest=json.load(open(folder/'manifest.json'))['files']
    measures=Measures(np.load(ROOT/'text/eval.npy'),np.load(ROOT/'corpus_words_eval/spans.npy'),
                      np.load(ROOT/'corpus_cloze/layout.npy'),np.load(ROOT/'text/groups.npy'))
    masks=measures.masks
    pairs=[]
    for p in sorted(folder.glob('s*/text.npz')):
        with np.load(p) as z:
            if 'memory_y' not in z:continue
            assert sha(p)==manifest[str(p.relative_to(folder))]
            seed,arm=p.parent.name[1:].split('_',1)
            values=exchanged({k:z[k] for k in ['base_loss','memory_y','memory_prior','public','responsibility','raw_loss','fixed_loss']},masks)
            pairs.extend(dict(arm=arm,seed=int(seed),**v) for v in values)
    assert pairs
    out=ROOT/(stage+'_routing')
    out.mkdir()
    dump(out/'swap.csv',pairs)
    shutil.copy(HERE/'routing_audit.py',out/'routing_audit.py')
    seal(out,dict(source=sha(folder/'manifest.json'),swap='permutation i -> i + half modulo n, same position, aggregate routing'))
if __name__=='__main__':run(sys.argv[1])

