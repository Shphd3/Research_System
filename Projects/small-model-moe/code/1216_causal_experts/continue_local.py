"""Recover interrupted synthetic batches without rerunning any completed arm."""
from util import *
import subprocess as sp,sys,shlex
from registry import register

def relaunch(tag,split,source=None,w=None):
    root=ROOT/tag
    if source is not None and not root.exists():
        assert w is not None
        original=ROOT/source
        assert (original/'DONE').exists()
        root.mkdir()
        shutil.copytree(original/'src',root/'src')
        args=shlex.split((root/'src/argv.txt').read_text())
        import re
        args[2]=re.sub(r'\d+$',str(w),args[2])
        assert args[2] in ('corpus_badge'+str(w),'corpus_rare32w'+str(w))
        args[3]=str(root)
        args[args.index('--seeds')+1]=str(2000+w)
        (root/'src/argv.txt').write_text(shlex.join(args)+'\n')
        sp.run(['bash','-ec','sha256sum -- *.py *.sh *.md *.txt > code.sha256'],cwd=root/'src',check=True)
        save(root/'continuation.json',dict(source=source,sha=sha(original/'src/code.sha256'),changed=['seed','dataset','output']))
    pr=root/'src'
    sp.run(['sha256sum','--check','--status','code.sha256'],cwd=pr,check=True)
    av=shlex.split((pr/'argv.txt').read_text())
    assert av[:2]==['python','train.py'] and av[3]==str(root)
    dat=av[2]; i=av.index('--arms')+1;j=next((p for p in range(i,len(av)) if av[p].startswith('-')),len(av))
    seeds=av[av.index('--seeds')+1:]
    seeds=seeds[:next((p for p,x in enumerate(seeds) if x.startswith('-')),len(seeds))]
    arms=av[i:j]
    assert len(seeds)==1 and len(set(arms))==len(arms)
    prefix='s'+seeds[0]+'_'
    dst=ROOT/'interruptions'/tag/str(time.time_ns())
    dst.mkdir(parents=True)
    sp.run([sys.executable,'tools/check_assets.py','--strict','--asset','ce1216_'+dat,'--output',str(dst/'checked.json')],cwd=REPO,check=True)
    if not (root/'manifest.json').exists():
        if not (root/'checked.json').exists():shutil.copy(dst/'checked.json',root/'checked.json')
        missing=[]
        for a in arms:
            f=root/(prefix+a)
            if (f/'metrics.json').is_file():
                m=json.load(open(f/'metrics.json'))
                assert m['checkpoint']['sha256']==sha(f/'final.pt')
                assert m['model']['arm']==a and m['seed']==int(seeds[0])
                continue
            if f.is_dir():
                f.rename(dst/f.name)
            missing.append(a)
        cmd=av[:i]+missing+av[j:]
        save(dst/'record.json',dict(tag=tag,source=sha(pr/'code.sha256'),missing=missing,argv=cmd))
        print('Preserved',len(arms)-len(missing),'complete, running',missing,flush=True)
        env={**os.environ,'RELEASE':tag,'CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        if missing:
            with (root/('continue_'+dst.name+'.log')).open('x') as log:
                sp.run([sys.executable,'-u',*cmd[1:]],cwd=pr,check=True,env=env,stdout=log,stderr=sp.STDOUT)
        assert len(list(root.glob('s*/metrics.json')))==len(arms)
        (root/'DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+'\n')
        register(tag)
    if split=='trained':
        assert '--smoke' not in av
        return
    if split is None:
        if '--smoke' not in av:raise ValueError('only a smoke may omit the audit here')
        for path in root.glob('s*/metrics.json'):
            met=json.load(open(path))
            assert met['smoke']['max_diff']<1.e-5 and met['updates']==6
        return
    audit=ROOT/(tag+'_'+split+'_badge')
    if not (audit/'manifest.json').exists():
        if audit.exists():audit.rename(dst/audit.name)
        sp.run([sys.executable,'-u',str(pr/'badge_audit.py'),tag,split],check=True)
    print('complete',tag,flush=True)

if __name__=='__main__':
    t=sys.argv[1]
    if t in ['s7','s8']:
        for w in (16,17,18):relaunch(f'{t}_w{w}','eval',t+'_w16' if w>16 else None,w)
    else:relaunch(t,'dev')

