"""Check the earliest change in the all-path experiment and its replay."""
from universal import *
from score import write
import torch
def same(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
def main():
    out=ROOT/'checks/u35_rounding'
    out.mkdir()
    result=[]
    for k in ['n','b']:
        for w in [82404,82405,82406]:
            for x in 'HL':
                a,b,r=[next((ROOT/t/'train').glob(f'{w}_{x}_01_*')) for t in ['u30'+k,'u35'+k,'u35r'+k]]
                s=[read(p/'start.json') for p in (a,b,r)]
                for key in ['stream','prior','initial','post']:
                    assert len(set(v[key] for v in s))==1
                for name in ['refine.json']:
                    f,h,j=[read(p/name) for p in (a,b,r)]
                    for t in (f,h,j):del t['calibration_sec']
                    assert f==h==j
                with np.load(a/'updates.npz') as ref,np.load(b/'updates.npz') as other,np.load(r/'updates.npz') as repeat:
                    index=np.flatnonzero(np.any(ref['rows']!=other['rows'],axis=1))
                    first=int(index[0])
                    change=ref['rows'][first]-other['rows'][first]
                    assert all(np.array_equal(ref[z],repeat[z]) for z in ['rows','count','lr','tail_count'])
                v=[read(p/'metrics.json') for p in (a,r)]
                assert v[0]['final']==v[1]['final']
                for p,m in zip((a,r),v):assert sha(p/'final.pt')==m['sha']
                l,t=[torch.load(p/'final.pt',map_location='cpu',weights_only=False) for p in (a,r)]
                for key in ['optimizer','model','step','data_cursor','tokens']:assert same(l[key],t[key]),key
                result.append(dict(arch=k,seed=w,dose=x,changed_step=3025+first,
                    gradient_difference=change[2],cols=','.join(map(str,np.flatnonzero(change))),exact=True,
                    original=v[0]['sha'],shared=v[1]['sha'],separate=read(b/'metrics.json')['sha']))
    write(out/'results.csv',result)
    shutil.copy(HERE/'rounding.py',out)
    seal(out,dict(description='U30 vs U35 first unequal gradient; U35r exact replay of U30',same=len(result)))
if __name__=='__main__':main()
