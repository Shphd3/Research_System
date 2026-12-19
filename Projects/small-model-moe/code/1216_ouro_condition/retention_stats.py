"""Summarize native exits and controlled paths. Never condition primary rates on success."""
from tables import ROOT,np,Path,TOK,json
from inputs import sha
from analyze import save,paired
import sys
def read(base,stem,n):
    seq=[]
    for k in range(0,n,16):
        with np.load(base/f'{stem}{k:03d}.npz') as z: seq.append(dict(z))
    assert all(b.keys()==seq[0].keys() for b in seq)
    return {key:np.concatenate([b[key] for b in seq]) for key in seq[0]}
def token(i):return TOK.decode([int(i)]).strip()
def exits(out):
    base=ROOT/'r5b'
    metadata=json.loads((base/'done.json').read_text())
    assert sha(Path(__file__).with_name('exits.py'))==metadata['exits.py']
    a=np.load(ROOT/'r2/main/input.npz')
    data=read(base,'b',256)
    groups=a['table']; labels=a['label']; idx=np.arange(256)
    events={};rows=[];comparisons=[]
    for key,v in data.items():
        arm=key[:-1] if '_' not in key else key[:-3]
        end=int(key[-1]);start=0 if arm=='base' else int(key[-3])
        goal=a['code'][idx,labels^{'base':0,'shop':2,'both':3}[arm]]
        hit=events[key]=v[:,0]==goal
        rows.append(dict(arm=arm,edit_after=start,exit=end,hits=int(hit.sum()),n=len(hit),
                         strict=int((hit&(v[:,1]==1)).sum()),**paired(hit,np.zeros(len(hit)),groups)))
    for x,y in [('shop1_4','shop3_4'),('both1_4','both3_4'),('shop1_4','shop1_2'),
                ('shop1_4','shop1_3'),('both1_4','both1_2'),('both1_4','both1_3')]:
        comparisons.append(dict(lhs=x,rhs=y,**paired(events[x],events[y],groups)))
    save(out/'exits.csv',rows);save(out/'exits_paired.csv',comparisons)
def paths(out):
    rows=[];comparisons=[];answers=[]
    root=ROOT/'r6'
    meta=json.loads((root/'done.json').read_text())
    for file in ('silent_path.py','exits.py','retention.py','when.py','instrument.py'):
        assert sha(Path(__file__).with_name(file))==meta[file]
    assert sha(ROOT/'r4x/done.json')==meta['reference']
    for panel,form,left in [('repeat','main',128),('original','main',0),('wording','wording',0)]:
        a=np.load(ROOT/f'r4x/{form}.npz')
        ids=np.arange(left,left+128)
        g=a['table'][ids];label=a['label'][ids];target=label^2
        assert np.array_equal(np.unique(g,return_counts=True)[1],np.full(32,4))
        old=a['code'][ids,label]; new=a['code'][ids,target]
        d=read(root,panel+'_',128)
        assert set(d)==set(meta['paths'])
        values={}
        for arm,v in d.items():
            assert v.shape==(128,3,6) and np.isfinite(v).all()
            for t in range(3):
                r=v[:,t];p=r[:,0]
                gap=r[np.arange(128),target+2]-r[np.arange(128),label+2]
                yes=p==new;no=p==old
                values[arm,t]={'new':yes,'old':no,'gap':gap}
                rows.append(dict(panel=panel,path=arm,exit=t+2,new=int(yes.sum()),old=int(no.sum()),
                    other=int((~(yes|no)).sum()),n=len(p),strict_new=int((yes&(r[:,1]==1)).sum()),
                    mean_gap=float(gap.mean())))
            if panel=='repeat':
                for i in range(128):
                    answers.append(dict(row=i,table=int(g[i]),path=arm,old=token(old[i]),new=token(new[i]),
                         **{'exit'+str(t+2):token(v[i,t,0]) for t in range(3)},
                         **{'gap'+str(t+2):float(values[arm,t]['gap'][i]) for t in range(3)},
                         **{'ties'+str(t+2):int(v[i,t,1]) for t in range(3)}))
        for x,y in [('NMM','OMM'),('NOO','NMM'),('NNM','OOM'),('NNO','NNM'),('NOO','OOO'),
                    ('NNN','NNO'),('OON','OOO'),('NOM','NMM'),('NMO','NMM'),('NNM','NMM'),
                    ('NNO','OOO'),('NNN','NMM'),('NNN','OON'),('NNM','ONM')]:
            for metric in ('new','old','gap'):
                u,v=[values[arm,2][metric] for arm in (x,y)]
                comparisons.append(dict(panel=panel,lhs=x,rhs=y,metric=metric,
                                         n_gt=int((u>v).sum()),n_lt=int((u<v).sum()),**paired(u,v,g)))
        t2=values['NMM',0]['new'];t3=values['NNM',1]['new']
        for start,h,m,o in [(2,t2,'NMM','NOO'),(3,t3,'NNM','NNO')]:
            kept=values[m,2]['new']; back=values[o,2]['old']
            print(panel,start,'new then / kept masked / back old / both',
                  *[int(z.sum()) for z in (h,h&kept,h&back,h&kept&back)])
    save(out/'paths.csv',rows);save(out/'paths_paired.csv',comparisons);save(out/'repeat_items.csv',answers)
if __name__=='__main__':
    out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
    exits(out); paths(out)
