"""S9 preregistered paired effects, sign = first minus second, bootstrap over corpus segments."""
from stats import *
def collect(o,l):
    structure=json.load(open(l/'structure.json'))
    panel=np.load(o/'matched.npz')['ids']
    assert panel.shape==(1024,529) and not (panel==50256).any()
    wt=weights(len(panel))
    effects=[]; scales=[];rows=[]
    for case in 'base-15259 full-15259 nomix-15259 unet2-15259 latest-15259'.split():
        names=json.load(open(o/f'match_scores_{case}.json'));rows+=names
        tags={u['name']:u['chosen'] for u in names}
        tags['F']=structure['base-6000' if case.split('-')[0] in ['base','unet2','nomix'] else 'full-6000']['F']
        paired={}
        for span in ('short','long'):
            z=np.load(o/f'match_{span}_{case}.npz')
            assert np.array_equal(z['target'],panel[:,-16:])
            assert all(v.shape==(1024,16) and np.isfinite(v).all() for v in z.values())
            x={k:v.mean(-1,dtype=float) for k,v in z.items()}
            assert min(v.min() for k,v in x.items() if k.startswith('kl_'))>=-1e-8
            def col(k,prefix=''): return x[prefix+tags.get(k,k)]
            m={'A':x['A']}
            for p in ('','kl_'):
                for k in ['B','src8','raw8','short','F','angle','energy','product','m0','mF','rnd']:
                    m[p+k]=col(k,p)
                for i,j in [('short','F'),('angle','product'),('energy','product'),('F','product'),('F','src8'),('angle','F'),('energy','F'),('raw8','src8'),('mF','m0'),('mF','rnd'),('m0','rnd')]:
                    m[p+i+'-'+j]=col(i,p)-col(j,p)
            m['kl_gap_shrink']=m['kl_raw8-src8']-m['kl_mF-m0']
            m['posthoc_doc_more_mF']=(m['kl_mF-m0']>0).astype(float)
            effects+=ci(m,wt,case=case,span=span,docs=1024)
            paired[span]=m
            order='dir0 dirF before0 beforeF after0 afterF delta0 deltaF write0 writeF scale0 scaleF small parallel min_norm'.split()
            scale={k:x[k] for k in order}
            for k in ('dir','before','after','delta','write','scale'):
                scale[k+'_F-0']=x[k+'F']-x[k+'0']
            scales+=ci(scale,wt,case=case,span=span,docs=1024)
        m={}
        for p in ('','kl_'):
            a,b=(paired[s][p+'short-F'] for s in ('short','long'))
            m[p+'short-F_length_interaction']=a-b
            m[p+'gain_switch_over_F']=-b/2
            m[p+'gain_switch_over_window']=a/2
            m[p+'switch']=.5*(paired['long'][p+'short']+paired['short'][p+'F'])
        effects+=ci(m,wt,case=case,span='paired',docs=1024)
    write(l/'matched_effects.csv',effects)
    write(l/'branch_scales.csv',scales)
    write(l/'head_proxy.csv',rows)
if __name__=='__main__':collect(*map(Path,sys.argv[1:3]))
