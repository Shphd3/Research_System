"""Read-only evidence checks, including cross-run reconstruction of primary effects."""
from stats import *
from collections import defaultdict
import hashlib,ast
from functools import lru_cache
o,l=map(Path,sys.argv[1:3])
for f in Path(__file__).parent.glob('*.py'):
    ast.parse(f.read_text(),str(f))
@lru_cache(None)
def data(n):
    with open(l/(n+'.csv'),encoding='utf8') as f:return list(csv.DictReader(f))
def row(n,**keys):
    a=[r for r in data(n) if all(r[k]==v for k,v in keys.items())]
    assert len(a)==1,(n,keys,len(a));return a[0]
def z(n):return np.load(o/(n+'.npz'),allow_pickle=False)
def digest(v):return hashlib.sha256(np.asarray(v[:128],dtype='<i4').tobytes()).hexdigest()
def hashfile(f):
    m=hashlib.sha256()
    with open(f,'rb') as h:
        for chunk in iter(lambda:h.read(1<<21),b''):m.update(chunk)
    return m.hexdigest()
assert not list(o.glob('*.part'))
n=0;seen=set()
for p in sorted(o.glob('*.npz')):
    with np.load(p,allow_pickle=False) as d:
        for k,a in d.items():
            if a.dtype.kind in 'fiu':
                assert np.isfinite(a).all() and a.size,(p.name,k)
                n+=1
print('finite/readable npz files, numeric arrays',len(list(o.glob('*.npz'))),n)
for x in data('documents')+data('confirm_documents'):
    name='data_'+x['split']+'_'+x['domain']
    assert hashfile(o/(name+'.npz'))==x['sha256']
    ids=z(name)['ids']
    assert ids.shape==(int(x['n']),int(x['tokens']))
    for a in ids:
        key=digest(a);assert key not in seen;seen.add(key)
assert len(seen)==9728
segments=z('matched');ids=segments['ids']
val=np.load(o.parent/'1219_v6_long/input/val.npy')
assert all(int(x['val_row'])==j for x,j in zip(data('matched_documents'),segments['idx']))
assert np.array_equal(val[segments['idx'],:529],ids)
assert len(set(x['segment'] for x in data('matched_documents')))==1024
for j,r in enumerate(data('matched_documents')):
    for name,lo in [('first',0),('last',384)]:
        key=digest(ids[j,lo:]);assert key not in seen and key==r[name];seen.add(key)
print('prefixes, original and S9 endpoint windows',len(seen))
main='base-6000 full-6000 base-15259 full-15259 full-30518 nomix-15259 unet2-15259 latest-15259'.split()
wide='base-15259 full-15259 unet2-15259 nomix-15259 base-6000'.split()
mx=err=0.
for case in SCENARIOS:
    orig=z(case+'_one');d=z('delta_'+case)
    assert orig['A'].shape==(1024,2,8) and z(case+'_two')['A'].shape==(2048,2,8)
    err=max(err,*[float(abs(orig[k]-d[k]).mean()) for k in 'AB'])
    assert z('ask_'+case)['A'].shape==(2048,2,8)
    if case in main:
        for tag in ['task','cross']:assert z(tag+'_'+case)['A'].shape==(4096,2,8)
        for split in ['extra','far']:
            x=z('confirm_'+split+'_'+case)
            target=np.concatenate([z(f'data_{split}_{domain}')['ids'][:,-16:] for domain in ['web','news']])
            assert np.array_equal(x['target'],target)
            masks=z('masks_'+split+'_'+case)
            for k in masks:
                sums=masks[k].reshape(2,-1,32,16).sum((0,2));assert np.allclose(sums,32)
            for k in ('skip8','noM8','src8','raw8','F','short0','B8','both','src9'):
                s=row('confirm_effects',case=case,split=split,measure=k)
                assert abs(x[k].mean(dtype=float)-float(s['est']))<6e-9,(case,k)
    for split in ['test','long']:
        aa=[]
        for dom in ['web','news']:
            x=z('raw_'+split+'_'+dom+'_'+case)
            assert np.array_equal(x['target'],z('data_'+split+'_'+dom)['ids'][:,-16:])
            aa.append(x['A'])
        assert np.abs(z('str_'+split+'_'+case)['A']-np.concatenate(aa)).mean()<1e-4
        for k,v in z(f'choose_{split}_{case}').items():
            assert np.allclose(v.reshape(2,-1,32,16).sum((0,2)),32)
    if case in wide:
        x=z('wide_'+case);y=z('carry_'+case)
        for k,j in [('A','A'),('B','B'),('W8','o_both'),('W7','o_old')]:
            assert x[k].shape==(3072,1,16)
            mx=max(mx,float(abs(x[k][:,0]-y[j]).mean()))
        # Direct validation of crossed query effect, using log-probabilities and group-level differences.
        p=json.load(open(o/'vocab.json'))['rows']
        ix=np.arange(3072);lab=np.array([r['correct'] for r in p])
        def I(k):
            a=y[k].astype(float)
            return (a[ix,lab]-a[ix,lab^1])-(a[ix^1,lab]-a[ix^1,lab^1])
        diff=(I('s_both')-I('o_both'))-(I('s_old')-I('o_old'))
        paired=(diff[::2]-diff[1::2]).reshape(48,32).mean(1)
        s=row('carry_detail',case=case,part='jobs_minus_things',subset='all',measure='I',effect='Q8-Q7')
        assert abs(float(s['est'])-paired.mean())<6e-9 and (paired>0).sum()==int(s['positive_groups'])
assert mx<1e-4 and err<1e-4
print('S2r vs S1/S2 MAE max across 12 sets',err,'S10 vs S8 max across 5',mx)
for case in ['base-15259','nomix-15259','unet2-15259','full-15259','latest-15259']:
    for span in ['short','long']:
        x=z(f'match_{span}_{case}')
        assert np.array_equal(x['target'],ids[:,-16:])
        assert np.allclose(x['min_norm'],np.minimum(x['delta0'],x['deltaF']))
        for k in x:
            if k.startswith('kl_'):assert x[k].min()>-1e-8
        val=((x['kl_raw8']-x['kl_src8'])-(x['kl_mF']-x['kl_m0'])).mean()
        assert abs(val-float(row('matched_effects',case=case,span=span,measure='kl_gap_shrink')['est']))<6e-9
print('Paired effects, branch norm-matching, identical targets and allocation budgets confirmed')
with open(o/'timing_reps.csv') as f:
    q=defaultdict(list)
    for r in csv.DictReader(f):
        key=tuple(r[k] for k in ('batch','length','mode','impl','stage','series'))
        q[key].append(float(r['us']))
for r in data('timings'):
    vals=q[tuple(r[k] for k in ('batch','length','mode','impl','stage','series'))]
    assert len(vals)==31 and abs(np.median(vals)-float(r['median_us']))<1e-6
print('timing medians',len(data('timings')),'from',sum(map(len,q.values())),'timed samples')
print('PASS')
