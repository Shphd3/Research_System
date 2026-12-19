"""Independently generated tables for timing calibration and testing. No trained weights."""
from common import *
from e11data import variant
from e12data import zero_train
from e11_rounds import permute_codes
import data
from data import table_keys
DIR=ROOT/'inputs/e15_timing'
def generator(seed,source):
    t,p,m=source
    keys=set(table_keys(t))|set(table_keys(zero_train(t,m)))
    for d in p.values():keys.update(table_keys(d))
    b,a,o=[np.asarray(m[k]) for k in ['branches','aliases','items']]
    summary={};bank={}
    for j,kind in enumerate(['regular','rare']):
        for trial in range(10000):
            stream=1216591+j+trial*10000
            raw=data.make_panel(seed,stream,b,a,o,bool(j),[4,16][j],keys.copy())
            d=variant(raw,'J',[seed,89],True)
            block=torch.tensor(d['x'][::16].astype('i8'))
            assert len(block)==[192,256][j] and np.unique(d['table']).size==len(block)
            world=set()
            for f in [block,permute_codes(block,8),permute_codes(block,1),permute_codes(permute_codes(block,8),1)]:
                world.update(table_keys({'x':f.numpy()}))
            if len(world)!=4*len(block) or world.intersection(keys):continue
            keys.update(world)
            for name,h in d.items():bank[f'{kind}_{name}']=h
            summary[kind]=dict(n=len(d['x']),stream=stream,table_count=len(block),checked=len(world),overlap=0)
            break
        else:raise ValueError(seed)
    return bank,summary
def make():
    torch.set_num_threads(1)
    DIR.mkdir()
    write(DIR/'vocab.json',data.VOCAB)
    for e,offset in [('e15',82400),('e13',82200)]:
        for w in range(offset+int(e=='e13'),offset+13):
            mat=data.load_world(ROOT/'inputs'/f'{e}_confirm'/str(w))
            bank,s=generator(w,mat)
            np.savez_compressed(DIR/f'{w}.npz',**bank)
            write(DIR/f'{w}.json',s)
            print(e,w,s['regular']['stream'],s['rare']['stream'],flush=True)
    register_input(DIR,'data_cl_e15_timing_20261216_v1','E15 与 E13 冻结状态。192 张新常规表选读取轮次，256 张新低频表做交叉验证。工程与两批各 12 个世界。')
if __name__=='__main__':make()
