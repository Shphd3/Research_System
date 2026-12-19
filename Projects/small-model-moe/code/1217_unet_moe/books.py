"""Functional relatedness test using the original E15 inputs, including its held-out tables.

Look up a colour at a branch. A shipping plan transforms that colour before dispatch.
A plan's name is arbitrary. Frequent plans and the distinct new plans share parts of
the same function. No hand-chosen positions, families or relatedness reach the model.
"""
from universal import *
from registry import register

NAMES=['Express','Economy','Priority','Metro','Local','Freight','Air','Ground','Direct','Ocean','Standard','Parcel']
START=55
CODES=np.arange(16)
ROWS=np.arange(7,32,8)
LOW=128
HIGH=12160
PRE=64512
JOINT=8192
REPLAY=16384

def mappings(seed):
    r=np.random.default_rng([seed,121700])
    # Eight unseen arguments, four seen agreements, four seen disagreements.
    mask=np.array([2]*4+[1]*4+[0]*8)[r.permutation(16)]
    flip=np.flatnonzero(mask==2)
    parents=[]
    children=[]
    for _ in range(4):
        for trial in range(100000):
            p=r.permutation(16)
            c=p.copy();c[flip]=p[r.permutation(flip)]
            if np.any((p!=c)!=(mask==2)):continue
            if all(np.all(x!=y) for x in [p,c] for y in [CODES]+parents+children):
                parents.append(p);children.append(c);break
        else:raise ValueError(('No valid derangement',(seed,len(parents))))
    tab=np.stack([CODES,*parents,*parents,*children]).astype('i8')
    # 0 = original, 1..4 = common, 5..8 = wording variants, 9..12 = children.
    words=np.r_[73,r.permutation(12)+74]
    assert len(np.unique(words))==13
    assert np.all(np.sort(tab,1)==CODES)
    assert np.all((tab[1:5]!=tab[9:])==(mask==2)[None,:])
    return tab,mask,words

def doc(ix,x,y,p,tab,words):
    xx=x[ix].copy()
    xx[:,42]=71;xx[:,43]=words[p];xx[:,44]=72
    yy=(START+tab[p,y[ix]-START]).astype('u1')
    return xx,yy

def coupled(seed,source,low=LOW,high=HIGH):
    assert low+high==12288 and low%32==high%32==0 and low>0 and high>=low
    t=np.load(source/'arrays.npz')
    x,y=t['train_x'],t['train_y']
    regular=np.flatnonzero(t['rare_count']==0)
    rare=np.flatnonzero(t['rare_count'])
    assert len(regular)==PRE and len(rare)==1024
    tab,mask,words=mappings(seed)
    rng=np.random.default_rng([seed,121701])
    d={}
    def put(key,xy):
        a,b=xy
        assert len(a)==len(b) and a.shape[1]==45 and a.dtype==b.dtype==np.uint8
        d[key+'_x']=a;d[key+'_y']=b
    put('pre',doc(regular,x,y,0,tab,words))
    # Select identical table/questions and source colours in both counterbalanced arms.
    common=np.zeros(PRE,dtype=int)
    for raw in CODES:
        group=rng.permutation(np.flatnonzero(y[regular]==raw+START))
        start=0
        for k,samples in enumerate([high,high,low,low]):
            for synonym in (0,4):
                end=start+samples//32
                common[group[start:end]]=1+k+synonym
                start=end
        assert start==1536
    for dose in ['H','L']:
        p=common.copy()
        if dose=='L':
            ix=p!=0
            p[ix]=1+((p[ix]-1)^2)
        put(dose,doc(regular,x,y,p,tab,words))
        assert np.array_equal(np.bincount(p)[1:5]+np.bincount(p)[5:9],([high,high,low,low] if dose=='H' else [low,low,high,high]))
        for plan in range(1,9):
            assert len(set(np.bincount(y[regular[p==plan]]-START)))==1
    assert np.all(np.delete(d['H_x']!=d['L_x'],43,axis=1)==False)
    assert (d['H_y']!=d['L_y']).sum()==24576
    assert np.array_equal(np.bincount(d['H_y']),np.bincount(d['L_y']))
    # A new plan is introduced four times per (plan,argument) in each of eight segments.
    # Exactly the same rows, at the same times, are used by both arms.
    chosen=[]
    for raw in np.flatnonzero(mask):
        ids=rng.permutation(rare[y[rare]==START+raw])[:32]
        assert len(ids)==32 and len(np.unique(ids))==32
        chosen.append(ids)
    cells=np.stack(chosen,1).reshape(8,4,8)
    idx=rng.permutation(regular)[:JOINT+REPLAY]
    roles=np.zeros(len(idx),int)
    for j,group in enumerate(cells):
        slot=rng.permutation(1024)[:128]+1024*j
        idx[slot]=np.tile(group.ravel(),4)
        roles[slot]=np.arange(9,13).repeat(32)
    put('after',doc(idx,x,y,roles,tab,words))
    d['rare_count']=(roles>0).astype('u1')
    assert d['rare_count'].sum()==1024 and (t['rare_count'][idx]==d['rare_count']).all()
    for j in range(8):
        idx0=np.arange(1024)+j*1024
        for g in range(9,13):
            c=idx0[roles[idx0]==g]
            assert np.array_equal(np.bincount(y[idx[c]]-START,minlength=16),(mask!=0)*4)
    # Each evaluation table has all 16 original counterfactual rows.
    def held(panel,name,policies,nblocks):
        tx,ty=t[panel+'_x'],t[panel+'_y']
        groups=rng.permutation(len(tx)//16)[:nblocks]
        idx=(16*groups[:,None]+np.arange(16)).ravel()
        nr=len(idx)
        p=np.repeat(np.array(policies),nr)
        ids=np.tile(idx,len(policies))
        put(name,doc(ids,tx,ty,p,tab,words))
        d[name+'_raw']=ty[ids]
        d[name+'_plan']=p.astype('u1')
        which=ty[idx]-START
        assert all(np.bincount(which,minlength=16)>0)
        if name=='tail':
            a=d[name+'_y'].reshape(4,-1)
            assert np.all(a[::2]!=a[1::2])
    held('tail','tail',[9,10,11,12],128)
    held('old','old',[0],128)
    held('old','parent',list(range(1,9)),64)
    for k in ['tail','old','parent']:
        for bit in (1,4,8):
            alt=np.arange(len(d[k+'_y']))^bit
            assert np.all((d[k+'_y']==d[k+'_y'][alt])==(bit==4))
    t.close()
    return d,tab,mask,words

def verify(d,tab,mask,words,meta):
    a=np.full(86,-1)
    for b,aliases in zip(meta['branches'],meta['aliases'],strict=True):
        a[aliases]=b
    policy=np.full(86,-1)
    policy[words]=np.arange(13)
    keys=set()
    checks={}
    def tables(x):
        f=x.astype('i8')
        vals=np.sort((f[:,2:33:8]*71+f[:,4:33:8])*71+f[:,ROWS],axis=1)
        return set(vals.view(np.dtype('V32')).ravel().tolist())
    for name in ('pre','H','L','after','tail','old','parent'):
        x,y=d[name+'_x'],d[name+'_y']
        b=a[x[:,40]]
        p=policy[x[:,43]]
        assert min(b.min(),p.min())>=0
        chosen=(x[:,2:33:8]==b[:,None])&(x[:,4:33:8]==x[:,37:38])
        assert np.all(chosen.sum(1)==1)
        col=x[:,ROWS][chosen]
        assert np.array_equal(y,START+tab[p,col-START])
        if name=='after':
            assert (p>=9).sum()==1024 and np.all(p[JOINT:]==0)
        if name in ('tail','old','parent'):
            assert not (tables(x)&keys)
            assert np.array_equal(col,d[name+'_raw']) and np.array_equal(p,d[name+'_plan'])
        else:keys|=tables(x)
        checks[name]=dict(examples=len(y),digest=digest(x,y),per_plan=np.bincount(p,minlength=13).tolist(),
                          per_output=np.bincount(y-START,minlength=16).tolist())
    return checks

def create(seed):
    rel='inputs/books'+str(seed)
    out=ROOT/rel
    src=ROOT/('inputs/e15w'+str(seed))
    if not (out/'manifest.json').exists():
        parent=read(src/'manifest.json')
        check_files(src,parent['files'])
        meta=read(Path(parent['source'])/'checks.json')
        vocab=read(src/'vocab.json')+['For','send','Retail']+NAMES
        assert len(set(vocab))==len(vocab)==86
        d,tab,mask,words=coupled(seed,src)
        proof=verify(d,tab,mask,words,meta)
        out.mkdir()
        np.savez(out/'arrays.npz',**d)
        save(out/'vocab.json',vocab)
        save(out/'truth.json',dict(by_plan=tab.tolist(),by_source=mask.tolist(),words=words.tolist(),
               classes=['unseen agreement','seen agreement','seen exception'],checks=proof,
               aliases=meta['aliases'],branches=meta['branches'],items=meta['items']))
        save(out/'source.json',{str(p):sha(p) for p in [Path(__file__),src/'manifest.json',Path(parent['source'])/'checks.json']})
        seal(out,dict(id=registry_id(rel),kind='books',seed=seed,source=str(src),vocab=len(vocab),span=45,
                      high=HIGH,low=LOW,pre=PRE,common=PRE,joint=JOINT,review=REPLAY))
    register(rel)
if __name__=='__main__':
    for s in sys.argv[1:]:create(int(s))

