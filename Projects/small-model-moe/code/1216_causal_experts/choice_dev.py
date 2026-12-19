"""Decompose loss on first-occurrence low-frequency targets. Runs only on DEV."""
from util import *
import torch,sys,subprocess
from confirm import restore,novel_position
from real_results import previous
from measure import summarize_text

@torch.inference_mode()
def evaluate_checkpoint(path,docs,rare,fresh):
    m=restore(path)
    pred=[]
    for batch in docs.split(32):
        x=batch[:,:-1]
        y=batch[:,1:]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pieces=m.predict(x)
            raw=-m.target(pieces,x,y)
        result=novel_position(pieces[0],x,y,rare)
        newmass=result['novel_logmass']
        cond= -pieces[0].gather(-1,y[...,None]).squeeze(-1)+newmass
        pred.append(torch.stack([raw,cond,result['novel_rank'].float()],0).cpu().numpy())
    loss,choice,rank=np.concatenate(pred,axis=1)
    z=np.load(path/'dev.npz')
    error=loss-z['loss']
    assert abs(error.mean())<1.e-4
    sel=(z['bucket']>=2)&~z['seen']
    assert np.array_equal(sel,fresh)
    groups=summarize_text(dict(loss=loss,bucket=z['bucket'],seen=z['seen']))
    loss,choice,rank=(v[sel].astype(np.float64) for v in (loss,choice,rank))
    mass=loss-choice
    assert min(choice.min(),mass.min())>=-1.e-4
    return dict(positions=len(choice),entire=groups['nll'],tail=groups['tail']['nll'],first=loss.mean(),
                allocation=mass.mean(),choice=choice.mean(),hit=(rank==1).mean(),top10=(rank<=10).mean(),
                reciprocal=(1./rank).mean(),mean_absolute_error=np.abs(error.astype(np.float64)).mean(),
                max_error=float(np.max(np.abs(error))),signed_error=float(error.mean()),
                model_sha=sha(path/'final.pt'))

def worker(stage,index,r7x=False):
    torch.cuda.set_device(index)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    data=ROOT/'text'
    rows=np.load(data/'dev.npy')
    buckets=np.load(data/'groups.npy')
    fresh=(buckets[rows[:,1:]]>=2)&~previous(rows,len(buckets))
    docs=torch.tensor(rows.astype(np.int64),device='cuda')
    rare=torch.tensor(buckets>=2,device='cuda')
    base=ROOT/'remote'/stage
    plan=json.load(open(base/'release'/(stage+'.json')))
    out=ROOT/(stage+'_dev_choice') if r7x else base/'results/dev_choice'
    arms=plan['queues'][index]
    if r7x:arms=['dense','gridpast1','risk_all_10_dense','risk_all_10_gridpast1','risk_all_10_lex_free_dense','risk_all_10_lex_free_gridpast1']
    for a in arms:
        for s in plan['seeds']:
            name=f's{s}_{a}'
            p=base/'results/train'/name
            metrics=evaluate_checkpoint(p,docs,rare,fresh)
            save(out/(name+'.json'),metrics)
            print(name,*[round(metrics[k],5) for k in ['entire','tail','first','allocation','choice','hit','mean_absolute_error']],flush=True)

def run(stage):
    base=ROOT/'remote'/stage
    pilot=stage=='r7x'
    out=ROOT/(stage+'_dev_choice') if pilot else base/'results/dev_choice'
    out.mkdir()
    plan=json.load(open(base/'release'/(stage+'.json')))
    for name in ['choice_dev.py','real_results.py','confirm.py']:shutil.copy(HERE/name,out/name)
    if pilot:worker(stage,0,True)
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',str(HERE/'choice_dev.py'),stage,str(i)])
              for i in range(len(plan['queues']))]
        codes=[p.wait() for p in jobs]
        assert not any(codes),codes
    assert len(list(out.glob('s*.json')))==(6 if pilot else sum(map(len,plan['queues']))*len(plan['seeds']))
    seal(out,dict(partition='dev',train_stage=stage,targets=sha(ROOT/'text/dev.npy')))
if __name__=='__main__':
    if len(sys.argv)==2:run(sys.argv[1])
    else:worker(sys.argv[1],int(sys.argv[2]))

