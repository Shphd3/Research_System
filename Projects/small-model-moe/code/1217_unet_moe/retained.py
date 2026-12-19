"""Carry closed arms of a failed submission forward, without writing to the old tree."""
from universal import *
import subprocess
from matrix import jobs,verify_events

def link_tree(src,dest):
    def link(a,b):
        os.symlink(Path(a).resolve(strict=True),b)
        return b
    shutil.copytree(src,dest,copy_function=link)

def archive(stage,count):
    base=ROOT/'remote'/stage
    release=base/'release'
    receipts=base/'acp_receipts'
    statefile=sorted((receipts/'states').glob('*.json'))[-1]
    state=read(statefile)
    assert state['state']=='FAILED' and not (base/'results'/'DONE').exists()
    submit,=receipts.glob('submit-*.json')
    assert state['name'] in read(submit)['raw_output']
    subprocess.run(['sha256sum','-c','--quiet','code.sha256'],cwd=release,check=True)
    subprocess.run(['sha256sum','-c','--quiet','data.sha256'],cwd=release,check=True)
    code={x:sha(release/x) for x in ['engine.py','real_data.py','per_layer.py','scale_heads.py','phase_layout.py','matrix.py','terms.py']}
    assert all(sha(HERE/k)==v for k,v in code.items())
    recipe=read(release/(stage+'.json'))
    planned=dict(jobs(recipe,False))
    roots=base/'results'/'train'
    good={}
    for hit in sorted(roots.glob('*/metrics.json')):
        p=hit.parent
        c=read(p/'config.json')
        a=read(hit)
        st=a['info']
        ck=read(p/'checkpoints.json')['final.pt']
        assert planned[p.name]==c and not c['smoke'] and '5090' in st['gpu']
        assert st==read(p/'start.json') and st['seed']==c['seed']
        assert st['steps']==ck['step']==a['evals'][-1]['step'] and st['budget']==ck['tokens']
        assert a['evals']==read(p/'curve.json') and (p/('tail_%d.npz'%st['steps'])).exists()
        assert np.isfinite([a['first_loss'],a['last_loss'],a['seconds']]).all()
        assert sha(p/'final.pt')==ck['sha']==a['sha']
        verify_events(p,st['steps'],st['budget'],c['lb'],st.get('start_targets',0))
        good[p.name]=ck['sha']
    assert len(good)==count and count<len(planned)
    rel='models/'+stage+'_verified'
    d=ROOT/rel
    d.mkdir(parents=True)
    for name in good:link_tree(roots/name,d/name)
    evidence=[statefile,submit,release/'code.sha256',release/'data.sha256',base/'results'/'devices.csv',*sorted((receipts/'pod').glob('*.log'))]
    save(d/'proof.json',dict(original_job=state['name'],source=str(base),failure=state,
         evidence={str(k):sha(k) for k in evidence},code=code,complete=good,omitted=sorted(set(planned)-set(good))))
    seal(d,dict(id=registry_id(rel),source_job=state['name'],checkpoints=len(good)))
    from registry import register
    register(rel)

def populate(recipe,dest):
    d=ROOT/recipe['retained']
    assert registry_id(recipe['retained']) in recipe['extra_assets']
    assert sha(d/'manifest.json')==recipe['retained_sha']
    check_files(d,read(d/'manifest.json')['files'])
    a=read(d/'proof.json')
    assert a['original_job']==recipe['retry_of']
    assert all(sha(HERE/k)==v for k,v in a['code'].items())
    planned=dict(jobs(recipe,False))
    assert set(planned)==set(a['complete'])|set(a['omitted']) and not set(a['complete'])&set(a['omitted'])
    for name,expected in a['complete'].items():
        assert read(d/name/'config.json')==planned[name] and sha(d/name/'final.pt')==expected
        link_tree(d/name,dest/name)
    save(dest.parent/'retained.json',a)
    print('Verified retained arms',len(a['complete']),'missing',len(a['omitted']),flush=True)

if __name__=='__main__':archive(sys.argv[1],int(sys.argv[2]))

