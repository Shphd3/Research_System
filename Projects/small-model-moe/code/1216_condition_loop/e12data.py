"""Matched training interventions. The zero-exposure arm removes joint pairs even as distractors."""
from common import *
from e11data import variant,verify,filter_unseen
from data import CODE,VOCAB,table_keys
import data
seeds={'dev':list(range(81900,81905)),'confirm':list(range(82001,82013))}
arms=['J','P','C','Zero','I4','IU','IR','IK','IKshift']
def raw(seed,stage):
    return data.load_world(ROOT/'inputs'/f'e12_{stage}'/str(seed))
def zero_train(t,meta):
    z={k:v.copy() for k,v in t.items()}
    mask=t['rare'].copy()
    for k in ['obj','other']:
        z[k][mask]=(z[k][mask]+4)%16
    z['rare']=(z['obj']//4==z['branch']//2)
    seq=np.asarray(meta['items'])
    z['x'][:,CODE-3]=seq[np.where(z['order']%2==0,z['obj'][:,None],z['other'][:,None])]
    z['x'][:,37]=seq[z['obj']]
    return z
def check_zero(t,z,meta):
    mask=t['rare'];seq=np.asarray(meta['items'])
    assert mask.sum()==1024 and not z['rare'].any()
    assert (z['obj']//4!=z['branch']//2).all() and (z['other']//4!=z['branch']//2).all()
    assert np.array_equal(z['y'],t['y'])
    assert (z['x'][np.arange(len(z['x'])),CODE[z['target']]]==z['y']).all()
    assert np.array_equal(z['x'][:,37],seq[z['obj']])
    assert np.array_equal(z['x'][:,CODE-3],seq[np.where(z['order']%2==0,z['obj'][:,None],z['other'][:,None])])
    assert ((z['x']!=t['x']).sum(1)==mask.astype(int)*5).all()
    assert not (z['x'][~mask]!=t['x'][~mask]).any()
    for sl in (slice(None),CODE-3,37):
        a=z['x'][:,sl].reshape(-1);b=t['x'][:,sl].reshape(-1)
        assert np.array_equal(np.bincount(a,minlength=71),np.bincount(b,minlength=71))
    r=np.arange(128)
    expected=np.where(r//32==r%16//4,0,np.where((r//32+1)%4==r%16//4,704,672))
    assert np.array_equal(np.bincount(16*z['branch']+z['obj'],minlength=128),expected)
    inv=np.argsort(seq)
    # Read words back from every displayed record. Direct and distractor counts must both be zero in held cells.
    pair=np.argsort(meta['branches'])[z['x'][:,CODE-5]-15]//2
    assert (pair!=inv[z['x'][:,CODE-3]-39]//4).all()
def build(stage):
    src=ROOT/'inputs'/f'e12_{stage}'
    src.mkdir(exist_ok=True)
    write(src/'vocab.json',VOCAB)
    for seed in seeds[stage]:
        if not (src/str(seed)).exists():data.generate(src/str(seed),seed)
        t,p,meta=raw(seed,stage)
        z=zero_train(t,meta)
        check_zero(t,z,meta)
        fault={k:v.copy() for k,v in z.items()}
        fault['x'][t['rare'],37]=t['x'][t['rare'],37]
        try:check_zero(t,fault,meta)
        except AssertionError:pass
        else:raise AssertionError('query / record mismatch was accepted')
        assert t['aux'].sum()==36864
        summary=dict(seed=seed,zero_inputs=hashlib.sha256(z['x'].tobytes()).hexdigest(),original=meta['inputs'],wrong_query_rejected=True,
            untrained_cells=32,untrained_occurrences_in_questions=0,untrained_occurrences_in_records=0,rows_replaced=1024,marginals_match=True,
            P_C_common_original=int((~t['aux']).sum()),P_C_vary=int(t['aux'].sum()))
        write(src/str(seed)/'matched.json',summary)
    register_input(src,f'data_cl_e12_{stage}_20261216_v1','E12 '+stage+' 组合监督、同词角色与条件调用的配对语料，71 词。变换可由同一训练语料和保存的序号重建。')
def inputs(material,arm,seed):
    t,p,meta=material
    simple=arm in arms[4:]
    mode='I4' if simple else 'J'
    mat=t
    if not simple:
        z=zero_train(t,meta)
        check_zero(t,z,meta)
        if arm=='Zero':mat=z
        elif arm in ['P','C']:
            mat=dict(t,x=data.train_x(t,arm))
            assert (mat['x'][t['rare']]==t['x'][t['rare']]).all()
        # Changed P/C tables have repeated codes. None can collide with the four-code test tables.
        excluded=set(table_keys(z))|set(table_keys(t))
    tr=variant(mat,mode,[seed,89],False)
    ev={}
    for k,label in enumerate(['regular','rare','c1','c2']):
        d=variant(p[label],mode,[seed,90+k],True)
        if label in ['regular','rare']:
            if simple:d=filter_unseen(tr,d)
            else:
                keep=np.array([key not in excluded for key in table_keys({'x':d['x'][::16]})])
                assert keep.mean()>.98
                d={k0:v[keep.repeat(16)] for k0,v in d.items()}
                assert not set(table_keys(tr)).intersection(table_keys(d))
            verify(d,mode,True)
        ev[label]=d
    h=hashlib.sha256()
    for d in [tr,*ev.values()]:
        for k in ('x','y'):h.update(d[k].astype('<i4').tobytes())
    return tr,ev,h.hexdigest()
if __name__=='__main__':build(sys.argv[1])
