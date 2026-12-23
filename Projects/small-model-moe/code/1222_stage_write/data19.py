import os,json,csv,glob,hashlib,numpy as np
from pathlib import Path
from prepare import web,digest,sha,tok,out,write
import pyarrow.parquet as pq
O=Path(os.environ['SW_OUT']);L=Path(os.environ['SW_LOG'])
seen=set()
for z in ['1221_loopstudy','1221_read8v7']:
    for a in (out.parent/z).glob('data_*.npz'):
        seen.update(digest(v) for v in np.load(a)['ids'])
for x in np.load(out.parent/'1221_loopstudy/matched.npz')['ids']:seen.update([digest(x),digest(x[384:])])
for f in [out/'documents_index.csv',out/'heldout_index.csv',L.parent/'1222_write_timing/index.csv']:
    seen.update(v['prefix'] for v in csv.DictReader(open(f)))
ix=[]
def keep(tag,x,rows,j):
    a=O/(tag+'.npz')
    xs=np.array(x,np.int32)
    if not a.exists():np.savez(a,ids=xs,row=rows)
    assert np.array_equal(np.load(a)['ids'],xs)
    for i,r in enumerate(rows):ix.append(dict(panel=tag,slot=i,source=j,row=r,prefix=digest(xs[i])))
    print(tag,xs.shape,rows[0],rows[-1],sha(a),flush=True)
for panel,j,start,n,T in [('pilot',278,200,8,129),('main',268,6000,384,129),('hold',269,5000,256,129),('long',269,7000,128,513)]:
    xs=[];rows=[]
    for i,s in web(j):
        if i<start:continue
        a=tok.encode(s[:10*T+512],add_special_tokens=False).ids[:T]
        if len(a)!=T or digest(a) in seen:continue
        seen.add(digest(a));rows.append(i);xs.append(a)
        if len(rows)==n:break
    assert len(rows)==n
    keep(panel,xs,rows,j)
subjects='high_school_mathematics high_school_biology high_school_physics high_school_chemistry professional_law high_school_us_history high_school_european_history moral_disputes high_school_macroeconomics econometrics high_school_psychology professional_psychology professional_accounting marketing college_medicine professional_medicine'.split()
file,=Path('/data/share/109_cache_dir/hf_data/hub/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all').glob('test*.parquet')
assert sha(file)==file.resolve().name
ds=pq.read_table(file,columns=['subject','question']).to_pylist()
taken=set();prefix=set()
for tag,n,T,seed in [('m32',32,32,1222),('m24',16,24,122202)]:
    rng=np.random.default_rng(seed);xs=[];rows=[];used=set()
    for subject in subjects:
        c=0
        for i in rng.permutation([z for z,d in enumerate(ds) if d['subject']==subject]):
            a=tuple(tok.encode(ds[i]['question'],add_special_tokens=False).ids[:T])
            if len(a)<T or i in taken or a[:24] in prefix or a in used:continue
            used.add(a);xs.append(a);rows.append(i);c+=1
            if c==n:break
        assert c==n
    taken.update(rows);prefix.update(x[:24] for x in xs)
    print(hashlib.sha256(np.array(rows,dtype='<i4').tobytes()).hexdigest()[:16])
    idx=np.arange(n*16).reshape(16,n//2,2).transpose(1,0,2).ravel()
    keep(tag,np.asarray(xs)[idx],np.asarray(rows)[idx],'mmlu')
write(L/'index.csv',ix)
print('weight',sha(out.parent/'1220_pair/d384/run_base/weights_061036.pt'))
