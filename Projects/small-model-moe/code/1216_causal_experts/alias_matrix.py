"""Pair worlds and train in a frozen release, retaining completed jobs across restarts."""
from continue_local import relaunch,ROOT,HERE,sha,shutil,shlex,sp,sys,json,save
from real_results import verify
from alias_check import check
from pathlib import Path

def matrix(tag,trials,split):
    recipe=HERE/'recipes'/(tag+'.json')
    spec=json.loads(recipe.read_text())
    keys=sum(spec['queues'],[])
    epochs=spec.get('epochs',1)
    assert isinstance(epochs,int) and epochs>=1 and len(keys)==len(set(keys))
    base=ROOT/spec.get('source_smoke',tag+'smoke')
    relaunch(base.name,None)
    verify(base)
    refs={}
    for ck in base.glob('s*/metrics.json'):
        record=json.load(open(ck))
        assert record['smoke']['max_diff']<1.e-5 and record['model']['vocab']==116
        assert record['model']['arm'] not in refs
        refs[record['model']['arm']]=record['params']
    assert set(keys)<=set(refs)
    if 'source_smoke' not in spec:assert set(refs)==set(keys)
    fixed=base/'src'
    for w in spec['worlds']:
        for cond in spec['conditions']:
            if str(w) not in trials and str(w)+cond not in trials:continue
            key=spec.get('data_variant',cond)
            assert key==cond or (cond=='nested' and key=='switch')
            name=f'corpus_alias_{key}{w}'
            assert name in spec['data']
            data=ROOT/name;check(data)
            d=ROOT/f'{tag}_{cond}{w}'
            if not d.exists():
                d.mkdir();shutil.copytree(fixed,d/'src')
                f=d/'src'/'argv.txt'
                args=shlex.split(f.read_text())
                assert args[2].startswith('corpus_alias_') and args[3]==str(base)
                args[2]=name;args[3]=str(d);args.remove('--smoke')
                args[args.index('--seeds')+1]=str(2000+w)
                changed=['output','smoke','seed','dataset']
                if 'source_smoke' in spec:
                    ai=args.index('--arms')+1
                    assert set(args[ai:])==set(refs)
                    args[ai:]=keys
                    changed.append('arms')
                if epochs!=1:
                    assert '--epochs' not in args
                    args+=['--epochs',str(epochs)]
                    changed.append('epochs')
                f.write_text(shlex.join(args)+'\n')
                sp.run(['bash','-ec','sha256sum -- *.py *.sh *.md *.txt > code.sha256'],cwd=d/'src',check=True)
                shutil.copy(recipe,d)
                save(d/'continuation.json',dict(source=base.name,sha=sha(fixed/'code.sha256'),
                     changed=changed,recipe=sha(recipe)))
            assert json.load(open(d/'continuation.json'))['recipe']==sha(recipe)
            relaunch(d.name,'trained')
            verify(d)
            found=set()
            for ck in d.glob('s*/metrics.json'):
                v=json.load(open(ck));assert v['params']==refs[v['model']['arm']]
                found.add(v['model']['arm'])
                assert v['budget']==epochs*65536*35 and v['seed']==2000+w
            assert found==set(keys)
            if split!='train':
                sp.run([sys.executable,'-u','-c',
                  "from alias_audit import audit; import sys; audit(sys.argv[1],sys.argv[2])",d.name,split],
                  cwd=HERE,check=True)

if __name__=='__main__':matrix(sys.argv[1],sys.argv[3:],sys.argv[2])

