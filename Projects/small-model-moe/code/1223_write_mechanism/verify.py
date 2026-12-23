from stats import *
from pathlib import Path
import hashlib,math
from tokenizers import Tokenizer
with (L/'paired.csv').open() as f:
    rows={(r['panel'],r['metric']):r for r in csv.DictReader(f)}
def verify(tag,n):
    z=dict(np.load(O/f'full-1000_{tag}.npz'))
    get=lambda name:float(rows[tag,'full-1000_'+name]['mean'])
    for k,v in z.items():
        if k=='targets':continue
        assert v.shape[0]==n and np.isfinite(v).all()
        assert np.isclose(v.astype(float).mean(),get(k),rtol=1.e-8,atol=1.e-10)
    print(tag,'L6 more altered read and smaller loss',((z['6_absF']>z['5_absF'])&(z['6_dn_F'].mean(1)<z['5_dn_F'].mean(1))).sum(),n)
    for i in [4,7]:
        print('old projection minus old state',tag,i,get(f'{i}_dn_oldP')-get(f'{i}_dn_oldU'))
    print('L5-F minus L6-F',tag,get('5_dn_F')-get('6_dn_F'))
    print('range rho',tag,[(int(r['layer']),round(float(r['dn_K']),3)) for r in csv.DictReader(open(L/'association.csv')) if r['panel']==tag and r['case']=='full-1000'])
for tag,n in [('main',384),('fresh',256)]:verify(tag,n)
seq=np.load(O/'fresh.npz');z=np.load(O/'full-1000_fresh.npz')
tok=Tokenizer.from_file(str(O.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
i=72;j=7;t=97+j;seq_i=seq['ids'][i]
assert seq_i[t]==z['targets'][i,j] and seq['row'][i]==10080
print('example',tok.decode(seq_i[t-16:t].tolist()),'→',tok.decode([seq_i[t].item()]))
write('example.csv',[dict(panel='fresh',doc=i,shard=269,row=10080,position=t,arm=k,nll=float(z['ref'][i,j]+(z[k][i,j] if k!='native' else 0)),prob=math.exp(-float(z['ref'][i,j])-(float(z[k][i,j]) if k!='native' else 0))) for k in ['native','5_dn_K','5_dn_F','6_dn_F','5_dn_KF','5_dn_insert','5_dn_reweight']])
c=np.load(O/'cross.npz')
assert np.array_equal(c['y'],np.load(O/'spec.npz')['ids'][:,-32:])
print('matched norm max error',max(c[k].max() for k in c if k.startswith('err')))
print('cross diff',float((c['loss_55']-c['loss_66']).mean()))
for tag in ['main','fresh']:
    w=np.load(O/f'full-1000_{tag}.npz')['targets']
    for i in ['full-500','base-61036']+[f'{arm}-{s}' for arm in ['base','l5','l8'] for s in [500,1000,3000,6000]]:
        f=O/f'{i}_{tag}.npz'
        if f.exists():assert np.array_equal(np.load(f)['targets'],w)
        elif os.environ.get('COMPLETE'):raise ValueError(i)
keys=[]
for name in ['index.csv','spectrum_index.csv']:
    keys+=list(r['prefix'] for r in csv.DictReader(open(L/name)))
assert len(keys)==len(set(keys))==1160
for file in [*sorted(O.glob('*.npz'))]:
    with np.load(file) as f:assert all(np.isfinite(f[k]).all() for k in f)
print('all checked finite',len(list(O.glob('*.npz'))))
