from pathlib import Path
import csv,json,os
import numpy as np
from scipy.stats import spearmanr
L=Path(os.environ['WL']);O=Path(os.environ['WO']);S=Path(os.environ['SW_OUT'])
def write(name,rows):
    assert rows
    with (L/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
def boot(n):
    return np.random.default_rng(122327).multinomial(n,np.ones(n)/n,size=5000)
def ci(x):
    lo,hi=np.quantile(x,[.025,.975]);return dict(lo=lo,hi=hi)
def measure(m,z,panel,rows):
    keys=list(z);n=len(z[keys[0]]);a=np.column_stack([z[k] for k in keys]);assert np.isfinite(a).all()
    means=a.mean(0)
    b=m@a/n;lo,hi=np.quantile(b,[.025,.975],axis=0)
    for k,val,p,q in zip(keys,means,lo,hi):
        rows.append(dict(panel=panel,n=n,targets=n*32,metric=k,mean=val,lo=p,hi=q,positive=int((z[k]>0).sum())))
def training():
    v={};root=O.parent
    for arm,path in [('base','1220_pair/d384'),('l5','1222_write_train'),('l8','1222_write_train'),('full','1222_v7full')]:
        f=root/path/('run_'+arm);cfg=json.load(open(f/'config.json'));sm=json.load(open(f/'smoke.json'))
        if arm=='base':start=sm; c=cfg
        assert cfg['model']==dict(c['model'],kv_refresh_loops=cfg['model']['kv_refresh_loops']) and cfg['data_sha256']==c['data_sha256']
        assert sm['input_sha256']==start['input_sha256']
        if arm!='full':assert sm['initial_model_sha256']==start['initial_model_sha256']
        v[arm]={}
        for file in sorted((f/arm).glob('*.jsonl')):
            for line in file.open('rb'):
                if b'"event": "eval"' not in line:continue
                r=json.loads(line.strip(b'\x00'));step=r['step']
                if step>10000: continue
                assert r['tokens_seen']==step*130944 and r['eval_targets']==1047552
                if step in v[arm]:assert v[arm][step]==r['loss']
                v[arm][step]=r['loss']
    vals=[dict(step=i,trained=i*130944,targets=1047552,**{k:y.get(i,'') for k,y in v.items()}) for i in sorted(v['base'].keys()&v['l5'].keys()&v['l8'].keys())]
    print('latest per track',[(k,max(y)) for k,y in v.items()]);print('last ABC',vals[-1])
    write('train.csv',vals)
def summarize():
    rows=[];rho=[]
    for panel,n in [('main',384),('fresh',256)]:
        m=boot(n);z={}
        for f in sorted(O.glob('*-*_*.npz')):
            if not f.name.endswith('_'+panel+'.npz'):continue
            case=f.stem.split('_')[0]
            arm,step=case.split('-')
            with np.load(f) as d:
                assert d['ref'].shape==(n,32)
                seq=np.load((O if panel=='fresh' else S)/(panel+'.npz'))['ids']
                assert np.array_equal(seq[:,-32:],d['targets'])
                a={k:d[k].reshape(n,-1).mean(1,dtype=float) for k in d if k!='targets'}
            if case=='base-61036' and panel=='main':
                q=np.load(S/'main_raw.npz')
                assert np.abs(q['ref'].mean(1)-a['ref']).max()<.0001
                for i in [2,4,7]:
                    for k in ['K','F','KF']:
                        assert np.abs((q[f'n_one{i}_{i}_{k}']-q['ref']).mean(1)-a[f'{i}_dn_{k}']).max()<.0001
            for i in range(1,10):
                if f'{i}_dn_K' not in a:continue
                for v,w in [('dn_F','dn_K'),('dn_reweight','dn_insert'),('score','qAltScore'),('absF','qAltF'),('tv','qAltTV'),('dn_oldP','dn_oldU'),('dn_firstKF','dn_KF'),('dn_both','dn_firstKF')]:
                    if f'{i}_{v}' in a:a[f'{i}_{v}_vs_{w}']=a[f'{i}_{v}']-a[f'{i}_{w}']
                rho.append(dict(panel=panel,case=case,layer=i,docs=n,**{k:spearmanr(a[f'{i}_overlap'],a[f'{i}_'+k]).statistic for k in ['dn_K','kl_K','tv','dn_KF']}))
            if arm=='full':
                for i,j in [(2,3),(5,6),(8,9),(2,5),(5,8),(3,6),(6,9)]:
                    for field in ['overlap','k','f','readF','outF','readKF','outKF','dn_K','dn_F','dn_KF','kl_F','kl_KF','share','absF','score','tv']:
                        a[f'{i}minus{j}_{field}']=a[f'{i}_{field}']-a[f'{j}_{field}']
            z.update({case+'_'+k:u for k,u in a.items()})
        for arm,i in [('base',2),('l5',5),('l8',8)]:
            for k in ['dn_KF','dn_K','dn_F','dn_insert','dn_reweight','overlap','tv','outF']:
                keys=[f'{arm}-{s}_{i}_{k}' for s in [500,1000,3000,6000]]
                if not all(key in z for key in keys):continue
                a,b,c,d=[z[key] for key in keys]
                early=a-z[f'full-500_{i}_{k}'];late=b-z[f'full-1000_{i}_{k}']
                for name,w in [('vsD500',early),('vsD1000',late),('did',late-early),('from500to6000',d-a)]:z[f'{arm}_{i}_{name}_{k}']=w
        if z:measure(m,z,panel,rows)
    write('paired.csv',rows);write('association.csv',rho)
if __name__=='__main__':training();summarize()
