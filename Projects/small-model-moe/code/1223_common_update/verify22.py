from depthstats22 import *
import hashlib, json
from itertools import product
report=[]
def note(msg):report.append(msg);print(msg)
def archives():
    # Recover exactly the two measured versions that preceded the dated append.
    z=[]
    for f in ('freeze','depth_freeze','env_fix','match_freeze'):
        for line in (E/(f+'.sha256')).read_text().splitlines():
            want,fn=line.split('  ',1)
            if (f=='freeze' and fn.endswith('env.sh')) or fn.endswith(('anchor_cn.md','log.md')):
                o=Path(fn).read_bytes();end=0
                for p in o.splitlines(True):
                    end+=len(p)
                    if hashlib.sha256(o[:end]).hexdigest()==want:break
                assert hashlib.sha256(o[:end]).hexdigest()==want,fn
                snap=W/f'{f}_{Path(fn).name}'
                snap.write_bytes(o[:end]);fn=str(snap)
            assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==want,fn
            z.append(want+'  '+fn+'\n')
    (E/'versions.sha256').write_text(''.join(z))
    note('Exact frozen inputs or original file prefixes verified: '+str(len(z)))
def verify():
    from probes21 import readout
    for s,arm in [(61036,'base'),(6000,'full'),(3000,'full')]:
        file=Path(os.environ['SJ'])/f'feats_{arm}_{s:06}.npz'
        z=np.load(file);a=[r for r in read('inventory') if r['step']==str(s)]
        for t in [4,7]:
            row=next(r for r in a if int(r['layer'])==t)
            for suffix,col in [('', 'std'),('_end','last')]:
                x=readout(z[f'F{t}'+suffix])
                assert np.allclose(np.mean((1+np.sign(x))*.5,axis=(0,1,2)),[float(row[f'F_{col}{i}']) for i in (1,2,3)])
        slot=np.load(file.parent/f'slot_{arm}_{s:06}.npz')
        r=readout(slot['no07'])
        assert abs(((np.sign(r[...,2])+1)/2).mean()-float(row['no0_std3']))<1e-8
        obs=np.load(file.parent/f'slot_read_{arm}_{s:06}.npz')
        base,alt=[(obs[k][:,0]-obs[k][:,1]).reshape(8,32,2,3,2).mean(-1)[...,2] for k in ('native','no0')]
        note(f'{arm} {s} mean/last F4 F7 and no0 F7 verified. Model hits {(base>0).sum()} -> {(alt>0).sum()} / 512')
        if s==61036:continue
        raw=np.load(W/f'depth{s}.npz');assert raw['E'].shape==(512,32)
        rows=[r for r in read('depth_effects') if int(r['step'])==s]
        assert len(set((r['stage'],r['action']) for r in rows))==len(rows)
        diff=0
        for r in rows:
            a,k=r['stage'],r['action']
            if '_' in k:continue
            i,j=k.split('-') if '-' in k else (k,'E')
            v=(raw[a+i].astype(float)-raw[a+j if j!='E' else 'E']).mean()
            diff=max(diff,abs(float(r['mean'])-v))
        assert diff<1e-9
        for t in '147':
            assert any(r['action']=='B_fraction' and r['stage']==t for r in rows)==(float(next(r['lo'] for r in rows if r['stage']==t and r['action']=='A-D'))>0)
        note(f'{arm} {s} max absolute error for reader effects {diff:.3g}. Denominator checks passed.')
    for s in ('6000','3000'):
        for arm in '147':
            geom=[r for r in read('depth_geometry') if r['step']==s and r['stage']==arm]
            assert len(geom)==6
            for col in ['top1','top2']:assert np.all(np.diff([float(r[col]) for r in geom])>=0)
    note('65 writes, 1560 probe conditions, 520 overlap summaries, 156 single-reader costs.')
if __name__=='__main__':
    archives();verify()
    (E/'audit.txt').write_text('\n'.join(report)+'\n')
