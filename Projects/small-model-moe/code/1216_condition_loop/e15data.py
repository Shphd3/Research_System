"""Record-only scope with and without any low-frequency combinations."""
from common import *
from data import CODE,VOCAB
import data,e12data
seeds={'dev':[82400],'confirm':list(range(82401,82413))}
arms=['J','Rec','Pad','Row','ZeroRec','ZeroRow']
def raw(seed,stage):
    return data.load_world(ROOT/'inputs'/'e15_confirm'/str(seed))
def inputs(material,arm,seed):
    return e12data.inputs(material,'Zero' if arm.startswith('Z') else 'J',seed)
def build(stage):
    src=ROOT/'inputs'/'e15_confirm'
    src.mkdir(exist_ok=True)
    write(src/'vocab.json',VOCAB)
    assert stage=='confirm'
    for seed in seeds['dev']+seeds[stage]:
        if not (src/str(seed)).exists():data.generate(src/str(seed),seed)
        t,p,meta=raw(seed,stage)
        a=e12data.zero_train(t,meta);e12data.check_zero(t,a,meta)
        x=t['x']
        assert np.array_equal(CODE,np.arange(7,32,8))
        assert (x[:,CODE-6]==VOCAB.index("At")).all() and (x[:,CODE+1]==VOCAB.index(".")).all()
        assert (x[:,CODE-4]==VOCAB.index('the')).all() and (x[:,CODE-1]==VOCAB.index('code')).all()
        assert (x[:,36]==VOCAB.index('the')).all() and (x[:,39]==VOCAB.index('at')).all()
        assert np.all((15<=x[:,CODE-5])&(x[:,CODE-5]<23)) and np.all((39<=x[:,CODE-3])&(x[:,CODE-3]<55))
        assert np.all((23<=x[:,40])&(x[:,40]<39)) and np.all((39<=x[:,37])&(x[:,37]<55))
        write(src/str(seed)/'matched.json',dict(seed=seed,trained=int(t['rare'].sum()),
            zero_inputs=hashlib.sha256(a['x'].tobytes()).hexdigest(),zero_rare=int(a['rare'].sum()),equal_marginals=True))
        print(seed,int(t['rare'].sum()),int(a['rare'].sum()),flush=True)
    register_input(src,f'data_cl_e15_{stage}_20261216_v1','E15 '+stage+' 首轮口令位置可见范围，原频率与未见组合配对，71 词。')
if __name__=='__main__':build(sys.argv[1])
