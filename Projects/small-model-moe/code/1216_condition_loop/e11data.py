"""Controlled tasks. Never pass positions or labels to a language model."""
from common import *
import data
from data import CODE,VOCAB,table_keys
SEEDS={'dev':[81730,81731,81732,81733,81734],'confirm':list(range(81801,81813))}
ARMS=['J','B','I','BD','B4','I4','JD','D']
def build(stage):
    src=ROOT/'inputs'/f'e11_{stage}'
    src.mkdir(exist_ok=True)
    write(src/'vocab.json',VOCAB)
    for seed in SEEDS[stage]:
        if not (src/str(seed)).exists():data.generate(src/str(seed),seed)
        else:data.load_world(src/str(seed))
    register_input(src,f'data_cl_e11_{stage}_20261216_v1','E11 '+stage+' 71 词四格分部口令，45 个前缀词，1 个有效答案。由 E10 独立生成器与 E11 变换共同定义。')
def raw(seed,stage):
    return data.load_world(ROOT/'inputs'/f'e11_{stage}'/str(seed))
def altpair(exclude,ncat,seed):
    r=np.random.default_rng(seed)
    scores=r.random((len(exclude),ncat))
    np.put_along_axis(scores,exclude,2.,1)
    return scores.argsort(axis=1)[:,:2]
def rearrange(x,order):
    return np.take_along_axis(x,order,1)
def variant(z,arm,subseed,test,validate=True):
    x=z['x'].copy()
    n=len(x)
    idx=np.arange(n)
    o=z['order']
    rev=o.argsort(1)
    c=rearrange(x[:,CODE],rev)
    b=rearrange(x[:,CODE-5],rev)
    i=rearrange(x[:,CODE-3],rev)
    a=z['branch']%2
    assert (x[:,37]==i[:,0]).all()
    if arm in ('JD','BD'):x[:,40]=b[idx,2*a]
    if arm in ('B','BD'): c=c[:,[0,0,2,2]]
    if arm=='I':c=c[:,[0,1,0,1]]
    if arm in ('B4','I4'):
        sel=slice(0,None,8) if test else slice(None)
        if arm=='B4':
            alt=altpair(b[sel][:,[0,2]]-15,8,subseed)+15
            b[:,[1,3]]=np.repeat(alt,8,axis=0) if test else alt
            x[:,CODE-5]=rearrange(b,o)
            x[:,CODE-3]=39
        else:
            alt=altpair(i[sel][:,[0,1]]-39,16,subseed)+39
            i[:,[2,3]]=np.repeat(alt,8,axis=0) if test else alt
            x[:,CODE-3]=rearrange(i,o)
            x[:,CODE-5]=15
    x[:,CODE]=rearrange(c,o)
    m=2 if test else 1
    zz=x.copy()
    if test: zz[:,37]=i[:,1]
    x=np.stack([x,zz],axis=1)[:,:m].reshape(-1,45)
    cell=2*a[:,None]+np.arange(m)
    if arm=='B4':cell=cell//2*2
    if arm=='I4':cell=cell%2
    t=np.take_along_axis(rev,cell,1).reshape(-1)
    y=x[np.arange(n*m),CODE[t]]
    d=dict(x=x,y=y,target=t,branch=np.repeat(z['branch'],m),obj=x[:,37]-39,table=np.repeat(z['table'] if test else idx,m))
    if validate:
        verify(d,arm,test)
        if arm in ('J','JD','D','B','BD','B4'):assert np.array_equal(y[::m],z['y'])
    return d
def verify(d,arm,test):
    x=d['x']; n=len(x)
    assert np.array_equal(d['y'],x[np.arange(n),CODE[d['target']]])
    if test:
        xx=x.reshape(-1,16,45)
        assert np.all(xx[:,:,np.r_[2:33:8,4:33:8,7:33:8]]==xx[:,:1,np.r_[2:33:8,4:33:8,7:33:8]])
        for bit,pos in ((8,40),(1,37),(4,40)):
            dif=x!=x[np.arange(n)^bit]
            assert np.all(dif.sum(1)==dif[:,pos])
            if bit!=4 or arm not in ('BD','JD'): assert dif[:,pos].all()
            rel=(bit==8 and arm not in ['I','I4']) or (bit==1 and arm not in ['B','B4','BD'])
            assert ((d['y']!=d['y'][np.arange(n)^bit])==rel).all()
def filter_unseen(train,p):
    # A table means the unordered set of four literal records.
    seen=set(table_keys(train))
    keys=table_keys({'x':p['x'][::16]})
    keep=np.array([k not in seen for k in keys])
    assert keep.sum()>=10
    return {k:v[keep.repeat(16)] for k,v in p.items()}
def inputs(material,arm,seed):
    train,panels,meta=material
    tr=variant(train,arm,[seed,89],False)
    ev={}
    for k,tag in enumerate(('regular','rare','c1','c2')):
        arm_d=variant(panels[tag],arm,[seed,90+k],True)
        ev[tag]=filter_unseen(tr,arm_d) if tag in ('rare','regular') else arm_d
        if tag in ('regular','rare'):verify(ev[tag],arm,True)
    h=hashlib.sha256()
    for d in [tr,*ev.values()]:
        for k in ['x','y']:h.update(d[k].astype('<i4').tobytes())
    return tr,ev,h.hexdigest()
if __name__=='__main__':
    build(sys.argv[1])
