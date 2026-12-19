"""Prefix and terminal A0 comparisons using the same held-out 2048-token contexts."""
from universal import *
from a0_inputs import BASE,MEANS,TOKENS,config
from a0_eval import panels,aggregates
from a0_paired import paired_summary
import csv

def write(path,table):
    with path.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

def source(tag,stop):
    group=ROOT/'remote'/tag
    d=group/'results'
    train=d/'train'
    h=read(train/'source.json')
    spec=read(group/'release'/(tag+'.json'))
    arm=spec['variant']
    assert h['model']==config(arm)==spec['train']
    assert h['identity']==read(BASE/'initial.json') and h['params']['total']==507988992
    assert read(d/'engineering_checked.json')['last_step']==3
    head=spec.get('first_done',0)
    if stop==3816:
        cert=read(group/'execution_certificate.json')
        assert cert['completion']['history']==sha(train/'metrics.jsonl')
        assert read(d/'manifest.json')['job']==cert['job']['name']
    rows=[]
    for raw in (train/'metrics.jsonl').open():
        if len(rows)+head==stop:break
        rows.append(json.loads(raw))
    if head:
        old=Path(spec['resume_from']).parent.parent
        assert old.name=='train' and read(old/'source.json')['contract']==h['contract']
        prev=[json.loads(a) for a in (old/'metrics.jsonl').read_text().splitlines()[:head]]
        assert len(prev)==head
        rows=prev+rows
    assert len(rows)==stop
    target=read(BASE/'batches.json')
    for j,(row,e) in enumerate(zip(rows,target[:stop],strict=True),1):
        assert row['optimizer_step']==j
        assert [row['global_sample_mask_sha256'],row['effective_tokens_per_update'],row['tokens_seen']]==e[:3]
        assert abs(row['learning_rate']-e[3])<1e-12 and row['original_a0']==e[4] and row['global_sample_id_sha256']==e[-1]
        assert row['lm_loss']==row['total_loss'] and 0<row['lm_loss']<50
    positions={};refs={}
    for step,n in zip((1908,3816),TOKENS):
        if step>stop:continue
        p=old if step<=head else train
        a=p/f'heldout_{step:09d}.npz'
        z=read(a.with_suffix('.json'))
        assert z['step']==step and z['sha']==sha(a) and z['bias_unchanged']
        assert z['source']==sha(BASE/'eval.npy')
        ix=read(p/'milestones'/f'token_{n:012d}'/'manifest.json')
        assert ix['complete'] and ix['tokens_seen']==n and ix['optimizer_step']==step
        with np.load(a) as v:
            assert int(v['tokens'])==n and aggregates(v['loss'])==z['metrics']
            np.testing.assert_array_equal(v['seq_ids'],np.arange(1024))
            positions[n]=v['loss']
            refs[str(a)]=z['sha']
        assert rows[step-1]['tokens_seen']==n
    return arm,rows,positions,dict(tag=tag,heldout=refs,identity=sha(train/'source.json'),
            prefix=digest(np.array([r['lm_loss'] for r in rows],dtype='f8')),
            budget=h['budget'],verified=stop==3816,driver=h['driver'],torch=h['torch'],host=h['host'])

def windows(label,rows,step):
    a=rows[:step]
    seconds=sum(t['step_seconds'] for t in a)
    elapsed=sum(x['elapsed_seconds']-y['elapsed_seconds'] if x['elapsed_seconds']>=y['elapsed_seconds']
                else x['elapsed_seconds'] for x,y in zip(a,[dict(elapsed_seconds=0.)]+a[:-1]))
    for n in [25,50,100,250,step]:
        last=a[-n:];mass=sum(v['effective_tokens_per_update'] for v in last)
        speed=sum(v['step_seconds'] for v in last)
        def val(k):
            return sum(v[k]*v['effective_tokens_per_update'] for v in last)/mass
        yield dict(model=label,steps=step,tokens=a[-1]['tokens_seen'],last=n,mass=mass,
                nll=val('lm_loss'),historical=val('original_a0'),delta=val('lm_loss')-val('original_a0'),
                tps=mass/speed,gross_tps=a[-1]['tokens_seen']/elapsed,update_sec=seconds,
                end_update_sec=elapsed,peak_gib=max(t['peak_reserved_gib'] for t in a))

def main(dest,stop,*tags):
    stop=int(stop)
    assert stop in (1908,3816) and 1<=len(tags)<=8
    check_files(BASE,read(BASE/'manifest.json')['files'])
    models={};info={};train=[];curves=[]
    for tag in tags:
        arm,rows,y,record=source(tag,stop)
        assert arm not in models
        models[arm]=y;info[arm]=record
        for s in (1908,3816):
            if s<=stop:train.extend(windows(arm,rows,s))
        for v in rows:
            curves.append(dict(model=arm,**{k:v[k] for k in ('optimizer_step','tokens_seen','effective_tokens_per_update',
                'learning_rate','lm_loss','original_a0','valid_tokens_per_second','step_seconds','elapsed_seconds','gradient_norm')}))
    old=np.load(BASE/'historical.npy')
    masks=panels()
    assert [int(u.sum()) for u in masks.values()]==[2097152,1264730,595671,236751,167779,68972]
    labels=[*models,'historical']
    pairs=[(m,n) for i,m in enumerate(labels) for n in labels[i+1:]]
    scores=[];paired=[]
    for j,(s,n) in enumerate(zip((1908,3816),TOKENS)):
        if s>stop:continue
        x={k:v[n] for k,v in models.items()}
        assert abs(old[j].mean(dtype='f8')-MEANS[j])<1e-9
        x['historical']=old[j]
        a,b=paired_summary(x,masks,pairs,draws=4096,seed=121713)
        scores.extend(dict(tokens=n,**z) for z in a)
        paired.extend(dict(tokens=n,**z) for z in b)
        for z in b:
            assert z['lower']+z['higher']+z['ties']==z['n'] and z['valid_draws']==4096
            if z['bucket'] in ('all','tail_first','tail_seen'):
                print(n,z['model'],z['ref'],z['bucket'],*[round(z[l],6) for l in ('delta','lo','hi')])
    out=ROOT/'analysis'/dest
    out.mkdir()
    for name,t in [('summary',scores),('paired',paired),('windows',train),('curves',curves)]:write(out/(name+'.csv'),t)
    for name in ['a0_scores.py','a0_paired.py','a0_eval.py']:shutil.copy(HERE/name,out/name)
    seal(out,dict(training=info,stop=stop,inputs=sha(BASE/'manifest.json'),masks=digest(*masks.values()),
             bootstrap='paired 1024 sequence slots with replacement, seed 121713, 4096 draws, 2.5/97.5 percentiles',
             denominator='all positions in panel, sampled together within each sequence. One initialization only',
             speed='tps excludes input, validation and checkpoint. gross_tps spans first update start up to end update before final evaluation'))
if __name__=='__main__':main(*sys.argv[1:])

