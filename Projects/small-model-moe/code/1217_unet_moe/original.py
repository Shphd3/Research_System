"""Read the exact 1216 tables and split files. All training examples are unmodified."""
from records import E15,base,variants
from universal import *
import e12data
from registry import register
def create(seed):
    key='inputs/e15w'+str(seed)
    d=ROOT/key
    if not (d/'manifest.json').exists():
        src=E15/str(seed)
        t,p,m=base.load_world(src)
        tr,ev,old=e12data.inputs((t,p,m),'J',seed)
        assert (tr['x']==t['x']).all() and (tr['y']==t['y']).all()
        d.mkdir()
        fields=dict(train_x=tr['x'].astype('u1'),train_y=tr['y'].astype('u1'),rare_count=t['rare'].astype('u1'))
        for k,alias in [('tail','rare'),('old','regular')]:
            for col in ('x','y'):fields[k+'_'+col]=ev[alias][col].astype('u1')
        np.savez(d/'arrays.npz',**fields)
        save(d/'vocab.json',base.VOCAB)
        save(d/'source.json',{str(p):sha(p) for p in [Path(__file__),Path(base.__file__),Path(variants.__file__),Path(e12data.__file__)]})
        seal(d,dict(id=registry_id(key),seed=seed,kind='e15',vocab=71,span=45,input_sha=old,source=str(src)))
    register(key)
if __name__=='__main__':
    for arg in sys.argv[1:]:create(int(arg))
