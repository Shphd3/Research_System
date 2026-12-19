"""Check model inputs, compare stored records, and audit stage-specific K/V interventions."""
from analyze import paired,save,ROOT
import json,numpy as np
from pathlib import Path
from inputs import sha,WEIGHT_SHA
from tables import prompts

def load(p):return json.loads(p.read_text())
def verify():
    for step in ['r1','r2','r3']:
        path=ROOT/step
        meta=load(path/'meta.json')
        assert meta['model']==WEIGHT_SHA
        for name in ['instrument.py','evidence.py','tables.py','run.py']+([] if step=='r1' else ['sites.py'] if step=='r2' else ['when.py']):
            assert meta[name]==sha(Path(__file__).with_name(name)),name
        if step=='r3':
            assert meta['bank']==sha(ROOT/'r2/main_bank.npz')
            assert meta['tables']==sha(ROOT/'when.json')
            continue
        qname='test.json' if step=='r1' else 'position.json'
        for n in ['source.json',qname]:assert meta[n]==sha(ROOT/n)
        for panel in ['main','wording','history','flip']+(['codes'] if step=='r2' else []):
            p=path/panel; cfg=load(p/'done.json')
            assert cfg['maxerr']==0 and cfg['rows']==(64 if panel=='main' else 32)
            rows=load(ROOT/qname)[:cfg['rows']]
            if panel=='codes':rows=[dict(r,codes=r['codes'][1:]+r['codes'][:1]) for r in rows]
            ref=prompts(rows,cfg['form'],cfg['history'])
            with np.load(p/'input.npz') as a:
                assert all(np.array_equal(a[k],ref[k]) for k in ref)
                assert (np.take_along_axis(a['x'],a['pos'],1)==a['code']).all()
            assert len(list(p.glob('b*.npz')))==cfg['rows']//4
            for file in p.glob('b*.npz'):
                with np.load(file) as batch:
                    z=batch['24_top'][:,0]
                    for t in cfg['taps']:
                        choices=batch[f'{t}_top']
                        assert (z==choices[:,0]).all()
                        for bit,arm in [(2,'queryshop'),(3,'queryboth')]:
                            assert np.array_equal(z[np.arange(len(z))^bit],choices[:,cfg['arms'].index(arm)])
            print('checked',step,panel,cfg['rows']*4)
    # The estimates at the last position must match even though the targets are independent.
    for name in ('main','wording','history'):
        a,b=(np.load(ROOT/sub/(name+'_bank.npz')) for sub in ('r1','r2'))
        for key in ['shop','item']:
            x=a[key][:,:b[key].shape[1]]
            assert np.array_equal(x,b[key][:,:,-1,:])
        a.close();b.close()
    print('same donor estimates at the last token confirmed')

def when():
    p=ROOT/'r3'
    cfg=load(p/'done.json')
    a=np.load(p/'input.npz')
    assert cfg['checks']=='exact' and int(cfg['n'])==128
    refs=prompts(load(ROOT/'when.json'),0,0)
    assert all(np.array_equal(a[k],refs[k]) for k in refs)
    ids=np.arange(128);target=a['code'][ids,a['label']^2];old=a['code'][ids,a['label']]
    results=[];cases={}
    blocks=[np.load(p/f'b{i:03d}.npz') for i in range(0,128,16)]
    for name in cfg['arms']:
        pred=np.concatenate([b[name] for b in blocks])
        tie=np.concatenate([b[name+'_ties'] for b in blocks])
        cases[name]=pred==target
        for metric,v in [('shop',pred==target),('strict',(~tie)&(pred==target)),('old',pred==old)]:
            results.append(dict(arm=name,metric=metric,hits=int(v.sum()),n=len(v),**paired(v,np.zeros_like(v),a['table'])))
    for b in blocks:b.close()
    for left,right in [('fourth','second'),('all','fourth'),('onlyV','onlyK'),('third','second'),('fourth','third')]:
        results.append(dict(arm=left+'-'+right,metric='difference',hits='',n=128,**paired(cases[left],cases[right],a['table'])))
    save(p/'rates.csv',results)
    for r in results:
        if r['metric'] in ('shop','difference'):print(r['arm'],r['hits'],np.round([r[x] for x in ('diff','lo','hi')],4))
if __name__=='__main__':when();verify()
