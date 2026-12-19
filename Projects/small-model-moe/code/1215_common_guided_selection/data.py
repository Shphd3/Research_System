"""E10 controlled training stream. Never use metadata for model inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

VOCAB = """<bos> At the uses has code . What Which does use at ? The is
Alder Birch Cedar Dale Elm Finch Glen Haven
North South East West Lake Hill River Bay Spring Valley Ridge Field Port Beach Park Wood
bottle hammer cup key lamp book clock ring brush box bag plate shoe ball pen chair
brown pink yellow silver green red blue black white orange purple gold gray violet amber olive""".split()
IDS = {w: i for i, w in enumerate(VOCAB)}
CODE = np.arange(7,32,8)
TOK = "At Alder the bottle uses code brown . ".split()*4
QUERY = "What code does the bottle use at South ? The code is".split()
BASE = [IDS[w] for w in ["<bos>"] + TOK + QUERY]
N = 65536
DEV = (81001,81002)
CONFIRM = range(81101,81113)
SIZES = dict(curve=1024,c1=3072,c2=3072,rare=4096,regular=6144)
assert len(IDS)==71 and len(BASE)==45 and BASE[37]==IDS["bottle"] and BASE[40]==IDS["South"]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def choose(r,n):
    return r.random((n,16)).argsort(axis=1)[:,:4] + 55

def other_items(r, items, times):
    # Permute the bucket labels without fixed points in each round.
    a = np.tile(items,(times,1))
    bad = np.ones(times,bool)
    out = a.copy()
    while bad.any():
        out[bad] = items[r.random((bad.sum(),len(items))).argsort(1)]
        bad = (out==a).any(axis=1)
    return out

def materialize(B,A,O,branch,obj,other,codes,order,alias,template,train):
    n=len(branch)
    x=np.tile(np.array(BASE,np.uint8),(n,1))
    x[:,2:33:8]=B[(branch[:,None]//2)*2+order//2]
    x[:,4:33:8]=O[np.where(order%2==0,obj[:,None],other[:,None])]
    x[:,5:33:8]=IDS["uses"]+template[:,None]
    x[:,CODE]=np.take_along_axis(codes,order,axis=1)
    x[:,33]=IDS["What"]+(template if train else 1-template)
    x[:,37]=O[obj]
    x[:,40]=A[branch,alias]
    target=((branch%2)[:,None]*2==order).argmax(1)
    opposite=(((branch%2)^1)[:,None]*2==order).argmax(1)
    # e0/e1 refer to the two branch indices in this pair, independent of query.
    y=x[np.arange(n),CODE[target]]
    return dict(x=x,y=y,target=target,opposite=opposite,branch=branch,obj=obj,other=other,
                rare=(obj//4==branch//2),order=order,alias=alias,template=template)

def table_keys(d):
    x=d["x"].astype(np.int64)
    cells=(x[:,2:33:8]*71+x[:,4:33:8])*71+x[:,CODE]
    return [row.tobytes() for row in np.sort(cells,axis=1).astype("<i4")]

def make_train(seed,B,A,O):
    r,perm,rp,rc = [np.random.default_rng([seed,i]) for i in (2,3,4,5)]
    start=r.integers(0,4,(8,16))
    sections=[]
    for seg in range(32):
        blocks=[]
        for pair in range(4):
            for rare,repeats in ((True,1),(False,21)):
                group=np.flatnonzero((np.arange(16)//4==pair)==rare)
                # Two branches contribute 'repeats' examples each per object.
                obj=np.tile(group,(2*repeats,1))
                slots=rp.random((len(group),2*repeats)).argsort(1).T
                br=2*pair+slots//repeats
                alt=other_items(r,group,len(obj))
                cycle=(start[br,obj]+seg*repeats+slots%repeats)%4
                aux=np.zeros(obj.shape,bool)
                if not rare:
                    picks=rp.random((2,len(group),repeats)).argsort(2)<12
                    aux=picks[slots//repeats,np.arange(len(group)),slots%repeats]
                blocks.append(np.stack([br,obj,alt,cycle//2,cycle%2,aux],axis=2).reshape(-1,6))
        sections.append(perm.permutation(np.concatenate(blocks)))
    br,obj,alt,alias,tmp,aux=np.concatenate(sections).T
    order=rc.random((N,4)).argsort(1)
    data=materialize(B,A,O,br,obj,alt,choose(rc,N),order,alias,tmp,True)
    data['aux']=aux.astype(bool)
    return data

def train_x(data, arm):
    x=data["x"].copy()
    if arm in ('P','C'):
        mask=data["aux"]
        rows=x[mask].copy()
        idx=data["order"][mask]
        # z is the other item's code in the queried branch.
        z=rows[np.arange(len(idx)),CODE[(idx==2*(data['branch'][mask,None]%2)+1).argmax(1)]]
        keep_y=idx%2==0
        if arm=='P':
            keep_y ^= (idx//2!=data["branch"][mask,None]%2)
        rows[:,CODE]=np.where(keep_y,data['y'][mask,None],z[:,None])
        x[mask]=rows
    return x

def make_panel(seed,stream,B,A,O,rare,per,used):
    rng=np.random.default_rng([seed,stream])
    rows=[]
    for pair in range(4):
        group=np.flatnonzero((np.arange(16)//4==pair)==rare)
        for obj in group:
            for _ in range(per//4):
                base=rng.permutation(4)
                for offset in rng.permutation(4):
                    order=np.roll(base,offset)
                    while True:
                        alt=rng.choice(group[group!=obj])
                        codes=choose(rng,1)[0]
                        cells=(B[2*pair+np.arange(4)//2]*71+O[[obj,alt,obj,alt]])*71+codes
                        key=np.sort(cells).astype("<i4").tobytes()
                        if key not in used:
                            used.add(key)
                            break
                    rows.append((pair,obj,alt,*codes,*order))
    t=np.repeat(np.array(rows),8,axis=0)
    variant=np.arange(len(t))%8
    d=materialize(B,A,O,2*t[:,0]+variant//4,t[:,1],t[:,2],t[:,3:7],
                  t[:,7:],(variant//2)%2,variant%2,False)
    d['table']=np.arange(len(t))//8
    return d

def validate(t,panels,B,A,O):
    assert t['x'].shape==(N,45)
    b,j=t['branch'],t['obj']
    low=t['rare']
    assert low.sum()==1024 and not t['aux'][low].any()
    assert np.all(t['aux'].reshape(32,-1).sum(1)==1152)
    combo=b*16+j
    expected=np.where(np.arange(128)//32==np.arange(128)%16//4,1,21)
    assert np.array_equal(np.bincount(combo),32*expected)
    assert (np.bincount(combo*4+t['alias']*2+t['template']).reshape(128,4)==8*expected[:,None]).all()
    for section in np.arange(N).reshape(32,-1):
        assert np.array_equal(np.bincount(combo[section]),expected)
        assert np.array_equal(np.bincount(combo[section][t['aux'][section]],minlength=128),
                              np.where(expected==1,0,12))
        assert (np.bincount(b[section])==256).all() and (np.bincount(j[section])==128).all()
        assert (np.bincount(t['other'][section])==128).all()
    p,c=train_x(t,'P'),train_x(t,'C')
    for x in (p,c):
        assert np.array_equal(x[~t['aux']],t['x'][~t['aux']])
        assert (x[np.arange(N),CODE[t['target']]]==t['y']).all()
        diff=x[np.arange(N),CODE[t['opposite']]]!=t['y']
        assert np.all(diff if x is p else (diff==~t['aux']))
    assert np.array_equal(np.sort(p[:,CODE],1),np.sort(c[:,CODE],1))
    assert ((p!=c).sum(1)==2*t['aux']).all()
    seen=set(table_keys(t))
    for name,z in {'train':t,**panels}.items():
        x=z['x']
        branch=z['branch']
        assert (x[:,40]==A[branch,z['alias']]).all()
        assert (x[:,37]==O[z['obj']]).all()
        assert (np.diff(np.sort(x[:,CODE],axis=1).astype(int),axis=1)>0).all()
        assert (z['obj']!=z['other']).all()
        assert ((z['other']//4==branch//2)==z['rare']).all()
        assert ((x[:,5:33:8]-IDS['uses'])==z['template'][:,None]).all()
        assert np.all((x[:,33]-IDS['What']==z['template'])==(name=='train'))
        match=(x[:,2:33:8]==B[branch,None])&(x[:,4:33:8]==x[:,37,None])
        assert (match.sum(1)==1).all() and (match.argmax(1)==z['target']).all()
        assert (x[np.arange(len(x)),CODE[z['target']]]==z['y']).all()
        if name=='train':
            continue
        keys=set(table_keys(z))
        assert len(keys)*8==len(x)==SIZES[name] and seen.isdisjoint(keys)
        seen.update(keys)
        paired=np.arange(len(x))^4
        assert np.array_equal(z["opposite"],z["target"][paired])
        assert ((x!=x[paired]).sum(1)==1).all()
        assert (z['rare']==(name in ('curve','rare'))).all()
        for index in np.unique(branch*16+z['obj']):
            selected=branch*16+z['obj']==index
            assert np.ptp(np.bincount(z['target'][selected],minlength=4))==0
    return dict(valid=True,train=N,low=int(low.sum()),per_rare=32,per_other=672,
                per_segment_aux=1152,holdout=SIZES,distinct_train=len(set(table_keys(t))),
                inputs={arm:hashlib.sha256(train_x(t,arm).tobytes()).hexdigest() for arm in 'UPCD'})

def generate(out,seed):
    rng=np.random.default_rng([seed,1])
    B,A,O=rng.permutation(8)+15,(rng.permutation(16)+23).reshape(8,2),rng.permutation(16)+39
    train=make_train(seed,B,A,O)
    seen=set(table_keys(train))
    panels={k:make_panel(seed,10+i,B,A,O,k in ('curve','rare'),n//(128 if k in ('curve','rare') else 384),seen)
            for i,(k,n) in enumerate(SIZES.items())}
    summary=validate(train,panels,B,A,O)
    out.mkdir()
    for name,data in [('train',train),*panels.items()]:
        np.savez(out/f'{name}.npz',**{k:v.astype(np.int16) if v.dtype==np.int64 else v for k,v in data.items()})
    summary.update(world=seed,branches=B.tolist(),aliases=A.tolist(),items=O.tolist(),
                   sha256={k.name:sha(k) for k in out.glob('*.npz')})
    write(out/'checks.json',summary)
    print('DATA',seed,summary['valid'],summary['low'],summary['distinct_train'],flush=True)

def load_world(path):
    meta=json.loads((path/'checks.json').read_text())
    all_data={}
    for name,h in meta['sha256'].items():
        assert sha(path/name)==h
        with np.load(path/name,allow_pickle=False) as archive:
            all_data[name[:-4]]={k:archive[k].astype(np.int64) if archive[k].dtype==np.int16 else archive[k] for k in archive}
    train=all_data.pop('train')
    report=validate(train,all_data,*[np.array(meta[k]) for k in ('branches','aliases','items')])
    assert report['inputs']==meta['inputs']
    return train,all_data,meta

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('stage',choices=('dev','confirm'))
    args=ap.parse_args()
    if args.stage=='confirm':
        assert json.loads((args.root/'dev.json').read_text())['ready']
    # For confirmation, root is the specific approved attempt that passed dev.
    base=args.root.parent if args.stage=='confirm' else args.root
    out=base/'inputs'/args.stage
    out.mkdir(parents=True)
    write(out/'vocab.json',VOCAB)
    for seed in ((81000,*DEV) if args.stage=='dev' else CONFIRM):
        generate(out/str(seed),seed)
    write(out/'manifest.json',{str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()})

