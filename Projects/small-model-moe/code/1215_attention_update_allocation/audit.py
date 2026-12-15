"""Check counted branches only. No writes to the raw evidence or the asset catalog."""
import io,sys,json,os,torch,hashlib,math
from pathlib import Path
import pandas as pd
from register import ROOT,REPO,sha
from telemetry import check_events
from read_real import read
R=ROOT/'registry'
A={'syndev':96,'syn':420,'newdev':272,'newtest':400,'newcheck':216,'moddev':408,'modtest':304,
   'ntpdev':96,'ntp':204,'ranks':180,'largedev':420,'large75':75,'repair':9,
   'syntax':108,'s9s2':48,'s9s3':48}
def finite(item):
    if torch.is_tensor(item):
        return (not item.is_floating_point()) or bool(torch.isfinite(item).all())
    if isinstance(item,dict):return all(map(finite,item.values()))
    if isinstance(item,(tuple,list)):return all(map(finite,item))
    return not isinstance(item,float) or math.isfinite(item)
def readtag(tag):
    idx=R/f'ckpt_a12_{tag}_20261215.json'
    d=read(idx)
    count=0;acc=[]
    for k in d['members']:
        n=k.get('tokens',0)
        p=Path(k['path'])
        if p.name!='final.pt' or n<32768:continue
        assert p.stat().st_size==k['bytes']
        assert sha(Path(k['meta']))==k['meta_sha256']
        t,s=(745472,832) if tag.startswith('s9')else(n,k['steps'])
        ev=check_events(p.parent,s,t)
        state_checked=bool(count%max(1,A[tag]//8)==0 or count==A[tag]-1)
        if state_checked:
            assert sha(p)==k['sha256']
            w=torch.load(p,weights_only=True,map_location='cpu')
            assert w['step']==s and w['tokens']==t and 'opt'in w and finite(w),(p,t,s)
        count+=1
        acc.append(dict(asset=d['id'],group=tag,directory=str(p.parent.relative_to(ROOT)),state_sample=state_checked,
                   tokens=n,steps=k['steps'],end_step=s,end_token=t,events=ev['count'],bytes=k['bytes'],sha256=k['sha256']))
    print(tag,count,len(set(z['directory']for z in acc)),sum(a['state_sample']for a in acc),flush=True)
    assert count==A[tag]
    pd.DataFrame(acc).to_csv(ROOT/'reviews/audit'/(tag+'.csv'),index=False)
    return acc
if __name__=='__main__':
    import multiprocessing as mp
    torch.set_num_threads(1)
    where=ROOT/'reviews/audit'
    where.mkdir(exist_ok=True)
    todo=sys.argv[1:] or list(A)
    if todo!=['combine']:
        with mp.get_context('fork').Pool(5)as pool:pool.map(readtag,todo,chunksize=1)
    if all((where/(k+'.csv')).is_file()for k in A):
        allruns=pd.concat([pd.read_csv(where/(k+'.csv'))for k in A])
        assert len(allruns)==3304 and not allruns.duplicated('directory').any()
        allruns.to_csv(ROOT/'reviews/verified_runs.csv',index=False)
        g=allruns.groupby('group').agg(arms=('directory','size'),endpoints_loaded=('state_sample','sum'),updates=('steps','sum'),
            targets=('tokens','sum'),each=('tokens','first'),min_events=('events','min'),storage_bytes=('bytes','sum'))
        g.loc[list(A)].to_csv(ROOT/'reviews/verified_groups.csv')
        print(g.sum().to_dict(),flush=True)
