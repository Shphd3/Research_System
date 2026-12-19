"""Review of implications of assuming an ideal exception gate. No training."""
from common import *
from e05data import load as load_world
from e05model import Compare
from synthetic import init
from measure import OUT,store,verified,bootstrap,immutable
from itertools import combinations
import pandas as pd
def waits(u):
    streak=np.ones_like(u[:,:,2:])
    for delta in range(3):streak&=u[:,:,delta:delta+streak.shape[2]]
    return 3+(~np.maximum.accumulate(streak,axis=-1)).sum(-1)
def behavioral(src,folder,stage):
    pair=[];coop=[];per=[]
    seeds=sorted((src/stage).glob('*'))
    for sub in seeds:
        world=int(sub.name)
        f=np.load(sub/'P3/measure.npz')
        data=f['history'][:,1:]
        rare=f['rare'];reg=f['reg']
        count=np.array([(rare%16==j%16).sum() for j in rare])
        correct=data[:,:,rare,1].transpose(0,2,1).astype(bool)
        old=np.stack([(1-data[:,:,reg[reg%16==cell%16],1]).sum(-1) for cell in rare],1)
        assert correct.shape==old.shape
        rule=waits(correct);joint=waits(correct&(old==0))
        assert (rule<=joint).all()
        names=jload(sub/'P3/completed.json')['arms']
        for i,name in enumerate(names):
            for a in sorted(set(count)):
                mask=count==a
                coop.append(dict(world=world,arm=name,exceptions_for_job=int(a),n=int(mask.sum()),joint=joint[i,mask].mean(),rule=rule[i,mask].mean(),
                    old_errors=old[i,mask,-1].mean(),target=correct[i,mask,-1].mean()))
            per.append(dict(world=world,arm=name,rule=rule[i].mean(),joint=joint[i].mean(),guard_cost=(joint[i]-rule[i]).mean(),ending_guard=old[i,:,-1].mean(),ever_rule=(rule[i]<=64).mean(),ever_joint=(joint[i]<=64).mean()))
        for path in sorted(sub.glob('P2_*')):
            info=jload(path/'summary.json')
            arr=np.load(path/'observations.npz')['history'].astype(float)
            now=arr[:,:,1].astype(bool);later=arr[:,:,5].astype(bool);oldok=arr[:,:,8]==0.
            a,b,c=waits(np.stack((now,later,later&oldok)))
            assert np.isclose(c.mean(),info['avg'])
            pair.append(dict(world=world,arm=info['mode'],rate=info['eta'],n=now.size,imm=now.mean(),post=later.mean(),joint=(later&oldok).mean(),old=oldok.mean(),lost=(now&~later).sum(),found=(later&~now).sum(),stayed=(now&later).sum(),imm_p=np.exp(-arr[:,:,0]).mean(),post_p=np.exp(-arr[:,:,4]).mean(),wait_imm=a.mean(),wait_post=b.mean(),wait_joint=c.mean(),guard_cost=(c-b).mean(),gap_cost=(b-a).mean()))
    store(folder,'jobs',coop)
    one=store(folder,'p2_replay',pair)
    multi=store(folder,'p3_replay',per)
    if stage=='smoke':return
    for k,z in [('p2',one),('p3',multi)]:
        w=pd.read_csv(folder/(k+'.csv'))
        assert (z.world==w.world).all() and (z.arm==w.arm).all()
        assert np.allclose(z['wait_joint' if k=='p2' else 'joint'],w.wait)
@torch.no_grad()
def restore(sub,stage,references,epoch):
    world=int(sub.name);pp=sub/'P3';cp=pp/f'e{epoch}.pt'
    if references:assert sha(cp)==references[str(cp)]
    w,z=load_world(world,'dev' if stage=='smoke' else stage,'cpu')
    initial=init(world,'cpu')
    gate=jload(pp/'completed.json');h=np.load(pp/'measure.npz')
    a=torch.load(cp,map_location='cpu',weights_only=False)
    p=Compare(w,initial,z,a['bases'],gate['base'])
    assert p.names==a['names'] and torch.equal(a['gates'],p.lut) and p.base==a['base']
    assert a['world']==world and a['step']==epoch*4*gate['width'] and a['tokens']==epoch*560*gate['width']
    p.p=a['model'];p.D=a['D']
    ids=w.bank[3::4]
    ref=p.evaluate(ids).numpy()
    prior=h['history'][:,epoch]
    ce_gap=float(np.abs(ref[:,:,0]-prior[:,:,0]).max())
    changed=np.where(ref[:,:,2]!=prior[:,:,2])
    assert ce_gap<.002
    # Derive default routing directly from the profession and routing seed. No answer or exception ID.
    pairs=np.array(list(combinations(range(4),2)))
    order=np.empty(16,dtype=int)
    order[np.random.default_rng(world+2000).permutation(16)]=np.arange(16)%6
    default=torch.from_numpy(np.eye(4,dtype='f')[pairs[order[np.arange(192)%16]]].mean(1))
    alt=.5-default
    assert torch.equal(default[w.reg_t],p.lut[0,w.reg_t]) and torch.equal(alt[w.rare_t],p.lut[0,w.rare_t])
    assert all(torch.equal(alt,p.lut[0]) or (alt[torch.from_numpy(t)]==p.lut[0,torch.from_numpy(t)]).all() for j in range(16) for t in [w.rare[w.rare%16==j]])
    plan={}
    for label,tb in [('trained',None),('default',default),('complement',alt),('off',default*0)]:
        if tb is not None:p.lut=tb.expand(p.h,-1,-1).contiguous()
        result=ref if label=='trained' else p.evaluate(ids).numpy()
        plan[label]=result
    logs=[];diff=[]
    for j,cell in zip(*changed):
        diff.append(dict(world=world,epoch=epoch,arm=p.names[j],cell=cell,prior=prior[j,cell,2],now=ref[j,cell,2],prior_hit=prior[j,cell,1],now_hit=ref[j,cell,1]))
    for name in ('o_Select','o_RandomPart','o_Match','o_Full','k_Select','k_RandomPart','k_Match','k_Full'):
        i=p.names.index(name);reg=w.reg;rare=w.rare
        assert np.array_equal(ref[i,reg],plan['default'][i,reg])
        assert np.array_equal(ref[i,rare],plan['complement'][i,rare])
        for label,pred in plan.items():
            v=pred[i]
            logs.append(dict(world=world,epoch=epoch,arm=name,gate=label,old=v[reg,1].mean(),rare=v[rare,1].mean(),old_ce=v[reg,0].mean(),rare_ce=v[rare,0].mean(),reg_changed=(v[reg,2]!=ref[i,reg,2]).mean(),rare_changed=(v[rare,2]!=ref[i,rare,2]).mean(),overall=.975*v[reg,3].mean()+.025*v[rare,3].mean()))
    err=dict(world=world,epoch=epoch,CE_max_error=ce_gap,changed=len(diff),n=ref.shape[0]*192)
    return logs,diff,err
def main(stage,attempt):
    torch.set_num_threads(2)
    src=ROOT/'e05'/stage/attempt if stage!='smoke' else ROOT/'local-engineering/sm05a'
    folder=OUT/f'e05_{stage}_{attempt}' if stage!='smoke' else OUT/'smoke'
    refs={}
    if stage!='smoke':
        cert=verified(src)
        refs={p['path']:p['sha256'] for p in jload(ROOT/'registry'/(cert['outputs'][-2]+'.json'))['members']}
    started=time.monotonic()
    behavioral(src,folder,stage)
    rows=[];mismatches=[];checks=[]
    for f in sorted((src/stage).glob('*')):
        for ep in ([1,2] if stage=='smoke' else [32,64]):
            results,errors,check=restore(f,stage,refs,ep)
            rows.extend(results);mismatches.extend(errors);checks.append(check)
            print('weights',check,flush=True)
    a=store(folder,'gate_audit',rows)
    store(folder,'weight_check',checks)
    if mismatches:store(folder,'weight_label_drift',mismatches)
    if stage!='smoke':
        vals=a[a.epoch==64].pivot(index='world',columns=['arm','gate'],values='rare')
        z=[]
        for arm in a.arm.unique():
            d=vals[arm]
            for gate in ('default','off'):
                cmp=bootstrap(100*(d.trained-d[gate]))
                z.append(dict(arm=arm,gate=gate,**cmp))
        store(folder,'gate_effect',z)
    print('verified frozen model CPU elapsed',time.monotonic()-started)
if __name__=='__main__':main(*sys.argv[1:])
