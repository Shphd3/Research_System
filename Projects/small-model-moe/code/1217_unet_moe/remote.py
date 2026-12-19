"""Single node independent experiments. Do not start a train job before all smoke checks."""
from universal import *
import subprocess
import traceback

def spawn(stage,out,mode,ngpu):
    dest=out/mode
    dest.mkdir()
    recipe=read(HERE/(stage+'.json')) if mode=='train' else {}
    if 'retained' in recipe:
        from retained import populate
        populate(recipe,dest)
    runs=[]
    for rank in range(ngpu):
        args=[sys.executable,'-u','matrix.py',stage+'.json',str(dest),'--rank',str(rank),'--size',str(ngpu)]
        if mode=='smoke':args+=['--smoke']
        with (dest/f'gpu{rank}.log').open('x') as logs:
            runs.append(subprocess.Popen(args,stdout=logs,stderr=subprocess.STDOUT,env=dict(os.environ,GPU_ID=str(rank))))
        print('started',rank,args,flush=True)
    codes=[r.wait() for r in runs]
    for i,rc in enumerate(codes):
        if rc:
            log=(dest/f'gpu{i}.log').read_text()
            print('worker failure',i,rc,log[-1800:],flush=True)
    assert not any(codes),codes

def verify(stage,out,mode,ngpu,local=None):
    where=out if local is None else local
    where.mkdir(parents=True,exist_ok=True)
    from matrix import jobs,verify_events
    d=out/mode
    expect=dict(jobs(stage,mode=='smoke'))
    runs={}
    for rank in range(ngpu):
        w=read(d/f'worker_{rank}.json')
        for name,digest0 in w:
            assert name not in runs and digest0
            runs[name]=(rank,digest0)
    assert expect.keys()==runs.keys()
    weights=file_digests([d/name/'final.pt' for name in runs])
    sources={};panels={};stems={};origin={};checked=[]
    for name,h in zip(runs,weights,strict=True):
        p=d/name
        rank,hash0=runs[name]
        c=read(p/'config.json')
        a=read(p/'metrics.json')
        st=a['info'];w=c['world'];k=c['dose']
        assert st==read(p/'start.json') and h==hash0==a['sha'] and c==expect[name]
        assert st['device']==rank and st['seed']==c['seed']
        assert sources.setdefault((w,k,c.get('refresh',0)),st['stream'])==st['stream']
        assert panels.setdefault(w,(st['post'],st['budget'],st['steps']))==(st['post'],st['budget'],st['steps'])
        size=tuple(c['arch'].get(k) for k in ('vocab','dim','depth','span','heads','stride'))
        if c['arch'].get('engine')=='per_layer':size+=('per_layer',bool(c['arch'].get('rotary')),)
        if 'fork' in c:
            size+=(k,c['fork']['source'])
            original=st['prior'] if ('refine' in c or 'context_gain' in c) else st['initial']
            assert origin.setdefault((w,k,c['fork']['source']),original)==original
            if not c['fork']['scales'] and not c['smoke'] and not c.get('refresh') and 'teacher' not in c:assert read(p/'replay.json')['exact']
        else:assert origin.setdefault((w,c['label']),st['initial'])==st['initial']
        if local is None or 'stem' in st:assert stems.setdefault((w,size),st['stem'])==st['stem']
        assert np.isfinite([a['first_loss'],a['last_loss'],a['seconds']]).all()
        assert a['evals']==read(p/'curve.json') and a['evals'][-1]['step']==st['steps']
        saves=read(p/'checkpoints.json')
        if stage.get('compact') and mode=='train':assert set(saves)=={'final.pt'}
        ck=saves['final.pt']
        assert h==ck['sha'] and st['budget']==ck['tokens'] and st['steps']==ck['step']
        with np.load(p/'updates.npz') as v:
            assert np.isfinite(v['rows']).all() and np.isfinite(v['lr']).all()
            assert v['count'].sum()+st.get('start_targets',0)==st['budget'] and len(v['count'])+st.get('cursor',0)==st['steps']
            from terms import check_steps
            check_steps(c,v['rows'])
        verification=verify_events(p,st['steps'],st['budget'],c['lb'],st.get('start_targets',0))
        checked.append(dict(name=name,**st,start_loss=a['first_loss'],end_loss=a['last_loss'],seconds=a['seconds'],
                            events=verification,ckpt=ck,ticks=[r['tokens'] for r in a['evals']],loss_terms=c['registry']))
    if mode=='smoke':
        restarts={r.parent.name:read(r) for r in d.glob('*_resume/restart.json')}
        assert restarts and all(z['exact'] and z['steps']>=8 and z['hash_a']==z['hash_b'] for z in restarts.values())
        save(where/'restart_checked.json',restarts)
    save(where/(mode+'_checked.json'),checked)
    print('checked',mode,len(checked),len(sources),len(stems),flush=True)

def launch(name):
    out=Path(os.environ['OUT'])
    stage=read(name+'.json')
    g=int(os.getenv('EXPERIMENT_GPUS','4'))
    assert g in (2,4) and len(stage['models'])>=g
    for mode in ['smoke','train']:
        if mode=='smoke' and stage.get('compact'):
            # Only new engineering runs use node-local staging. Retain the audit
            # proof and logs, not the disposable binary test states.
            import tempfile
            work=Path(tempfile.mkdtemp(prefix='um17-'+name+'-',dir='/tmp'))
            assert work.resolve()!=out.resolve() and not work.resolve().is_relative_to(out.resolve())
            spawn(name,work,mode,g)
            verify(stage,work,mode,g)
            for f in ('smoke_checked.json','restart_checked.json'):
                shutil.copyfile(work/f,out/f)
                assert sha(work/f)==sha(out/f)
            dest=out/'engineering'
            dest.mkdir()
            for src in (work/mode).glob('*.log'):
                shutil.copyfile(src,dest/src.name)
            save(dest/'storage.json',dict(storage='disposable node-local test states',training='persistent final states and all evaluation records'))
        else:
            spawn(name,out,mode,g)
            verify(stage,out,mode,g)

if __name__=='__main__':launch(sys.argv[1])

