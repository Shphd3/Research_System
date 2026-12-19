"""Paired frequency experiment. Copy the same audited release, changing only data, seed and destination."""
import sys,subprocess as sp,shlex,json,shutil
from util import ROOT, HERE, sha, save
from real_results import verify
from continue_local import relaunch


def run(stage,worlds,split='eval'):
    spec=HERE/'recipes'/(stage+'.json')
    cfg=json.load(open(spec))
    source=cfg.get('source_smoke',stage+'smoke')
    relaunch(source,None)
    smoke=ROOT/source
    verify(smoke)
    fixed=smoke/'src'
    names=sum(cfg['queues'],[])
    refs={json.load(open(z))['model']['arm']:json.load(open(z))['params'] for z in smoke.glob('s*/metrics.json')}
    assert len(set(names))==len(names) and set(names)<=refs.keys()
    for w in worlds:
        data=cfg['data'][cfg['seeds'].index(w+2000)]
        assert data in (f'corpus_rare32w{w}',f'corpus_thin64w{w}',f'corpus_badge{w}')
        mh=verify(ROOT/data)
        assert mh['world']==w and mh['train']==65536 and mh['vocab']==102
        expected={f'corpus_rare32w{w}':32,f'corpus_thin64w{w}':64,f'corpus_badge{w}':4}
        assert mh.get('exception_reciprocal',4)==expected[data]
        dest=ROOT/f'{stage}_w{w}'
        if not dest.exists():
            dest.mkdir()
            shutil.copytree(fixed,dest/'src')
            f=dest/'src'/'argv.txt'
            args=shlex.split(f.read_text())
            assert args[3]==str(smoke) and args[:2]==['python','train.py']
            assert set(args[args.index('--arms')+1:])==set(refs)
            assert args[args.index('--batch')+1]=='64' and args[args.index('--epochs')+1]=='1'
            args[3]=str(dest);args[2]=data;args.remove('--smoke')
            args[args.index('--seeds')+1]=str(w+2000)
            args[args.index('--arms')+1:]=names
            f.write_text(shlex.join(args)+'\n')
            sp.run(['bash','-ec','sha256sum -- *.py *.sh *.md *.txt > code.sha256'],cwd=dest/'src',check=True)
            shutil.copy(spec,dest)
            save(dest/'continuation.json',dict(source=source,sha=sha(fixed/'code.sha256'),
                  changed=['seed','dataset','output','smoke','arms subset'],recipe=sha(spec)))
        info=json.load(open(dest/'continuation.json'))
        assert sha(dest/spec.name)==info['recipe']==sha(spec)
        assert info['source']==source and info['sha']==sha(fixed/'code.sha256')
        relaunch(dest.name,split)
        verify(dest)
        found=set()
        for file in dest.glob('s*/metrics.json'):
            record=json.load(open(file));key=record['model']['arm']
            assert key in names and record['params']==refs[key] and record['seed']==2000+w
            assert record['budget']==2293760 and record['updates']==1024
            found.add(key)
        assert found==set(names)


if __name__=='__main__':run(sys.argv[1],list(map(int,sys.argv[3:])),sys.argv[2])

