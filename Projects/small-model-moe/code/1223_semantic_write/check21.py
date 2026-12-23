"""Independent arithmetic checks from the archived arrays, no model forward, no training."""
import csv,hashlib,json,math,collections,os,sys
from pathlib import Path
import numpy as np
G=Path(os.environ['SG']);J=Path(os.environ['SJ']);C=Path(os.environ['SX']);R=Path(os.environ['SR'])
from functools import lru_cache
@lru_cache(None)
def rows(name):
    return list(csv.DictReader((G/(name+'.csv')).open()))
def one(name,**kw):
    sel=[r for r in rows(name) if all(r[k]==str(v) for k,v in kw.items())]
    assert len(sel)==1,(name,kw,len(sel))
    return sel[0]
def near(x,y,tol=1.e-9):np.testing.assert_allclose(x,y,atol=tol,rtol=0.)
def acc(v):return (v>0)+0.5*(v==0)
def gap(z,k):
    # Independent arithmetic from the raw log probabilities and candidate orders.
    r=z[k].reshape(256,2,3,2,2).astype(float)
    return r[...,0].mean(-1)-r[...,1].mean(-1)
@lru_cache(None)
def rwt(k):
    return np.random.default_rng(1223).multinomial(256//k,[k/256]*int(256/k),(5000,k)).reshape(5000,-1)/256
@lru_cache(None)
def new_idx(k):
    n=int(256/k)
    return (np.random.default_rng(52017).integers(0,n,size=(8000,k,n),dtype=np.int32)+np.arange(k,dtype=np.int32)[None,:,None]*n).reshape(8000,256)
values=[]
def check(tag,v,r,k=8):
    x=np.array(v).reshape(256,-1).mean(-1);ne=np.array([float(r[j]) for j in ('mean','l95','h95')])
    direct=np.r_[np.mean(x),np.quantile(rwt(k)@x,[.025,.975])]
    near(ne,direct)
    y=x[new_idx(k)].mean(-1)
    lo,hi=np.quantile(y,[.025,.975])
    values.append(dict(measure=tag,units=len(x),mean=direct[0],l95=direct[1],h95=direct[2],independent_l95=lo,independent_h95=hi))
def asset_records():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for f in G.glob('*.sha256'):
        if f.name in ('archive.sha256','analysis.sha256','delivery.sha256'):continue
        for l in f.read_text().splitlines():
            h,p=l.split(maxsplit=1);p=Path(p);assert p.exists()
            assert sha(p)==h,(f,p)
    for q in json.loads((G/'assets.json').read_text())['assets']:
        path=Path(q['locations'][0]['path']);d=q['identity']
        assert (path.stat().st_size,path.stat().st_mtime_ns)==(d['bytes'],d['mtime_ns'])
        if q['id'].startswith('h21_src_'):
            cfg=json.loads((path.parent.parent/('run_'+q['id'].split('_')[-1])/'config.json').read_text())
            assert cfg['model']['seed']==42 and cfg['effective_tokens_per_update']==130944
            assert sha(path)==d['file_sha256']==cfg['source_sha256']['v7_arch.py']
    print('freeze, models, data: OK',flush=True)
def assignment():
    q=[json.loads(x) for x in (J/'questions.jsonl').read_text().splitlines()]
    assert len(q)==len(set(r['stem'] for r in q))==1024
    assert set(x['fam'] for x in q if x['fold']=='hold').isdisjoint(x['fam'] for x in q if x['fold']=='fit')
    a=[x for x in q if x['fold']=='hold'];assert len(a)==512
    assert len(set(x['fam'] for x in a))==256
    files=sorted(J.glob('p0_*_questions_plain_hold.npz'))
    for p in files:
        _,model,step,*_=p.name.split('_');s=int(step)
        z=np.load(p)
        assert np.max(z['errs'])<1.e-4 and np.all(np.isfinite(z['lp']))
        assert (z['lp']<=0).all()
        for k,ref in [('fam',np.repeat([x['fam'] for x in a],6)),('w',np.repeat([x['style']for x in a],6)),
                         ('g',np.tile(np.repeat(np.arange(3),2),512)),('order',np.tile([0,1],1536))]:
            assert np.array_equal(z[k],ref)
        m=gap(z,'lp')
        for j in range(3):
            u=acc(m[:,:,j])
            for style,key in [(0,'A'),(1,'B'),(2,'avg')]:
                rr=one('p0_semantics',model=model,step=s,mode='plain',level=j+1,style=key)
                v=u.mean(1) if style==2 else u[:,style]
                near(v.mean(),float(rr['mean']))
                quant=np.quantile(rwt(8)@v,[.025,.975]);near(quant,[float(rr['l95']),float(rr['h95'])])
            r=z['lp'].reshape(512,3,2,2)
            cnt=(r[:,j,:,0]>r[:,j,:,1]).all(-1).sum()
            near(cnt,float(one('order',model=model,step=s,level=j+1,cond='two_orders')['count']))
    assert len(files)==len([x for x in rows('p0_qa') if x['mode']=='plain'])
    print('P0',len(files),'points, all order, labels, family split, CIs: OK',flush=True)
    return q
def ridge(q):
    # Independent solution in feature space instead of the training Gram system.
    src=np.load(J/'feats_base_061036.npz')
    ev=np.array([r['fold']=='hold' for r in q]);sty=np.array([r['style'] for r in q]);leaf=np.array([r['leaf'] for r in q])
    methods={}
    for k in ['F1','F2','F4','F7']:
        x=src[k].astype('d');out=np.zeros((1024,3))
        for j in [0,1,2]:
            side=(leaf//(4>>j))%2
            for w in [0,1]:
                for n in range(1<<j):
                    part=(leaf//(8>>j))==n
                    train=part&(~ev)&(sty!=w);test=part&ev&(sty==w)
                    m=x[train].mean(0);z=x[train]-m
                    y=(1-2*side[train])
                    beta=np.linalg.solve(z.T@z+np.eye(x.shape[1])*.01*(z*z).sum(),z.T@y)
                    out[test,j]=((x[test]-m)@beta)*(1-2*side[test])
            near(acc(out[ev,j]).mean(),float(one('probes',obj=k,model='base',step=61036,condition='std',level=j+1)['mean']))
        methods[k]=acc(out[ev])
    d=methods['F2']-methods['F1']
    check('H1.F1.F2',d[:,0]-d[:,2],one('probe_deltas',obj='F',measure='A',model='base',condition='std',early=1,late=2,step=61036))
    print('H1 solved in feature space: OK',flush=True)
def test2():
    p=np.load(J/'maps_base_061036.npz')
    for t in [1,2]:
        a=np.concatenate([p['hi'+str(t)],p['lo'+str(t)]],axis=2)
        near(a.transpose(0,2,1)@a,np.tile(np.eye(8),(4,1,1)),3.e-6)
        f=f'h2_base_061036_{t}_questions_plain.npz';z=np.load(J/f);v=np.load(J/('aux_'+f))
        for ty in ['hi','lo','prj','rnd']:
            near(v['ref_target'],v[f't{t}_{ty}_tv'],3.e-5)
        d=gap(z,f't{t}_lo')-gap(z,f't{t}_hi')
        for g in [1,3]:
            check(f'H2.L{t}.G{g}',d[...,g-1],one('effects',test='h2',model='base',layer=t,mode='plain',level='G'+str(g),subset='all',measure='H-L'))
        print('H2',t,'TV error',max(abs(v['ref_target']-v[f't{t}_hi_tv']).max(),abs(v['ref_target']-v[f't{t}_lo_tv']).max()),flush=True)
    for t in [2,3]:
        for prefix,x,y,op in [('share','keepold_hi','erase_hi','gap'),('dose','hi_erase_g','hi_erase_b','erase_gap_equal')]:
            z=np.load(J/f'{prefix}_base_061036_{t}_web.npz')
            check(f'B.web.L{t}.{op}',z[x].astype('d')-z[y].astype('d'),one('dose_effect',step=61036,reader=t,group='hi',op=op),1)
def test3(s):
    z=np.load(J/f'h3_full_{s:06d}_6_questions_plain.npz')
    x=gap(z,'KF5')-gap(z,'KF4');ori=gap(z,'ref')
    old=np.load(J/f'old_full_{s:06d}.npz')
    for k in ['ref','KF4','KF5']:
        u=gap(old,'lp' if k=='ref' else k)
        near(acc(u),acc(gap(z,k)))
    for title,u in [('G1',x[...,0]),('G3',x[...,2]),('G3-G1',x[...,2]-x[...,0])]:
        check(f'H3.Full{s}.{title}',u,one('effects',model='full',step=s,layer=6,mode='plain',level=title,measure='benefit_KF',subset='all'))
    ix=np.digitize(ori,[-4,-2,-1,0,1,2,4])
    common=0;amount=np.zeros(3)
    for i in range(8):
        n=min(np.sum(ix[...,t]==i) for t in (0,2))
        if n:
            common+=n
            for t in [0,2]:amount[t]+=n*x[...,t][ix[...,t]==i].mean()
    for t in [0,2]:
        r=one('matched',model='full',step=s,layer=6,mode='plain',level=f'G{t+1}',measure='benefit_KF',subset='all')
        near(amount[t]/common,float(r['mean']));near(common/512,float(r['coverage']))
    v=np.load(J/f'slice_{s}_questions_plain_hold.npz')
    for i,k in [(0,'KF4'),(63,'KF5')]:near(gap(z,k),gap(v,f'm{i}'),1.e-5)
    for k in ['m'+str(j) for j in range(64)]:
        assert np.all(np.isfinite(v[k]))
    cells=acc(np.stack([gap(v,k)[:,:,2] for k in ['m0','m3','m60','m63']]))
    check(f'S1.Full{s}.interaction',cells[0]+cells[3]-cells[1]-cells[2],one('split_effects',step=s,mode='plain',level=3,node=-1,quantity='correct',component='interaction'))
    cmp=[]
    for m in ['plain','fill']:
        b=np.load(J/f'format_{s}_{m}_action.npz')
        assert float(b['guard'])<1.e-4 and max(b['errs'])<1.e-4
        a0,a1=[gap(b,k)[:,:,2]for k in ['old','new']]
        shift=acc(a1)-acc(a0)
        cmp.append(shift)
        check(f'S5.Full{s}.{m}',shift,one('format_effects',step=s,mode=m,score='full',quantity='correct',level=3))
        # Recovery of the mean preference component by node.
        mu={k:np.array([float(one('cal_params',step=s,mode=m,level=3,source=k,node=j)['offset'])for j in range(4)]) for k in ['old','new']}
        u=(mu['new']-mu['old']).repeat(64)*np.tile(np.repeat([1,-1],32),4)
        v1=acc(a0+u[:,None])-acc(a0)
        v2=acc(a1)-acc(a1-u[:,None])
        near((v1+v2).mean()/2,float(one('offset_cells',step=s,mode=m,deck='hold',method='hold_fit',measure='offset')['mean']))
    check(f'S5.Full{s}.gap',cmp[0]-cmp[1],one('format_gap',step=s,mode='fill',score='full',quantity='correct',level=3))
    b=np.load(J/f'web_{s}.npz')
    y=lambda k:b['6_dn_first'+k].astype('d')-b['6_dn_'+k].astype('d')
    check(f'Full{s}.web.F-K',y('F')-y('K'),one('web_delta',component='F-K',step=s),1)
    check(f'Full{s}.web.KF',y('KF'),one('web_delta',component='KF',step=s),1)
    w=np.load(J/f'webmix_{s}.npz')
    assert np.max(w['guard'])<1.e-4
    base,ends,withF,withK,ins,adjust,old=[w[j].astype(float)for j in ('44','55','45','54','5ins','5adj','5old')]
    near(base-ends,y('KF'),1.e-4)
    what={'FminusK':withK-withF,'replace_by_V4_at_K5':old-ends,
          'F':.5*(base-ends+withK-withF),'K':.5*(base-ends-withK+withF),
          'insert':.5*(withK-ends+adjust-ins),'reweight':.5*(withK-ends+ins-adjust)}
    for j,quantity in what.items():
        check(f'S9.Full{s}.web.{j}',quantity,one('web_mix',step=s,metric=j),1)
    print('Full',s,'G1/G3, match, split, format, bias, web, S9: OK',flush=True)
def verify():
    asset_records()
    q=assignment();ridge(q);test2()
    for s in [3000,6000]:
        if (J/f'format_{s}_fill_action.npz').is_file():test3(s)
    with (G/'recheck.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=values[0].keys());w.writeheader();w.writerows(values)
    print('checks',len(values),'original 5000 plus 8000 draws with new seed',flush=True)
if __name__=='__main__':verify()
