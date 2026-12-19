from analyze import ROOT,paired,save,np,json
from inputs import sha
from pathlib import Path
from tables import prompts
p=ROOT/'r4x'
info=json.loads((p/'done.json').read_text())
assert info['verified']
for key in ['tables.py','when.py','crosscheck.py','instrument.py','run.py']:
    assert info['meta'][key]==sha(Path(__file__).with_name(key))
rows=[];contrasts=[]
for panel,bank,form,left in [('original','main',0,0),('repeat','main',0,128),('wording','wording',3,0)]:
    assert sha(ROOT/'r2'/f'{bank}_bank.npz')==info['meta'][bank]
    source=ROOT/('when.json' if panel=='original' else 'repeat.json')
    expected=prompts(json.loads(source.read_text()),form,0)
    assert sha(source)==info['meta']['original' if panel=='original' else 'repeat']
    a=np.load(p/f'{bank}.npz')
    ids=np.arange(left,left+128)
    assert all(np.array_equal(a[key][ids],v) for key,v in expected.items())
    target=a['label'][ids]^2
    gold=a['code'][ids,target]
    base=a['code'][ids,a['label'][ids]]
    groups=a['table'][ids]
    assert len(np.unique(groups))==32
    batches=[np.load(p/f'{bank}_{k:03d}.npz') for k in range(left,left+128,16)]
    summary={}
    for name in info['modes']:
        pred=np.concatenate([b[name] for b in batches])
        ties=np.concatenate([b[name+'_tied'] for b in batches])
        sel=np.concatenate([b[name+'_weight'] for b in batches])
        assert sel.shape==(128,3,4)
        results={'new':pred==gold,'old':pred==base,'new_strict':(pred==gold)&~ties}
        for k in range(3):
            v=sel[:,k]
            at_new=(v.argmax(1)==target)&((v==v.max(1,keepdims=True)).sum(1)==1)
            results['selected'+str(k+2)]=at_new
            results['joint'+str(k+2)]=at_new&(pred==gold)
        for key,v in results.items():
            rows.append(dict(panel=panel,arm=name,metric=key,hits=int(v.sum()),n=128,
                             **paired(v,np.zeros(128),groups)))
        summary[name]=results['new']
        if name in ('second','fourth','all','V4','K4','noV4','early','noK4','old'):
            print(panel,name,*[int(results[m].sum()) for m in ['new','old','selected2','selected3','selected4','joint2','joint4']])
    for x,y in [('fourth','second'),('all','fourth'),('V4','K4'),('V4','all'),('all','noV4'),('all','noK4'),('all','early')]:
        contrasts.append(dict(panel=panel,contrast=x+'-'+y,**paired(summary[x],summary[y],groups)))
    for b in batches:b.close()
save(p/'rates.csv',rows);save(p/'paired.csv',contrasts)
