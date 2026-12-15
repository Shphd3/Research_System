"""Fixed 100-step switch in the shared control. No new selection choices."""
from word_fit import *
from local_records import stage
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
TAGS=('shared10','shared20','split20','ramp')
def control(t):
    rule=rates([('QK' if x=='split20' else 'shared',.48,.12) for x in TAGS])
    for i,tag in enumerate(TAGS):
        for b in ['Q','K']:rule[b][1][i]=10. if (tag=='shared10' or (tag=='ramp' and t<=100)) else 20.
    return rule
def dump_state(out,x,key,t):
    path=out/(f'step{t}.pt' if t in [100,500] else 'final.pt')
    torch.save(dict(parameters=x,conditions=TAGS,step=t,targets=t*N,optimizer='SGD-no-momentum',rep='fixed',
      seed=key,counter=t+1,batch=N,lr_rule='0.48 QK and 0.12 V. QK multiplier 10/20 on tail. ramp=10 through update 100 else 20.'),path)
    return path
def trial(out,p,tr,ts,board,key,n):
    out.mkdir()
    start=time.time();x=split(p,4)
    policies=[control(1),control(101)]
    h=[];losses=[];counts=[]
    err=0;ckerr=0
    for t in range(n+1):
        r=policies[int(t>=100)]
        h.append(inspect_groups(routed(ts,board,x,r,True),NC,EACH))
        if t in (100,500,n):
            f=dump_state(out,x,key,t)
            if t==100:
                for k,v in x.items():
                    ckerr=max(float((v[0]-v[3]).abs().max()),ckerr)
                assert ckerr<1e-6
                z=torch.load(f,map_location='cuda',weights_only=False)
                assert z['counter']==101 and z['targets']==N*100
                replay=advance(tr,draw(tr,key,z['counter'],N),z['parameters'],control(z['counter']))[0]
        if t==n:break
        b=draw(tr,key,t+1,N)
        x,l,_=advance(tr,b,x,r)
        if t==100:
            err=max(float((x[b]-replay[b]).abs().max()) for b in x)
            assert err<1e-6
            assert not torch.equal(x['Q'][0],x['Q'][3])
        losses.append(l)
        types=torch.where(b['k']>0,1+(b['k']-1)*12+b['p'],0)
        counts.append(torch.zeros(25,device='cuda').scatter_add_(0,types,torch.ones_like(types,dtype=torch.float32)))
    line,y,c=[torch.stack(z).cpu().numpy() for z in (h,losses,counts)]
    assert np.isfinite(line).all() and np.isfinite(y).all() and (c.sum(1)==N).all()
    np.savez_compressed(out/'scores.npz',history=line,train=y,counts=c)
    def local_logs(local):
        for j,label in enumerate(TAGS):
            for i,(a,b) in enumerate([(0,100),(100,n)]):
                q=float(.48*policies[i]['Q'][1][j,0,0])
                code_events(local,y[a:b,j],.48,N,label=label,start=a,extra={'updates/lr_QK_tail':q,'updates/lr_V':.12})
            code_check(local,label,n,N)
            lr=EventAccumulator(str(local/'tensorboard'/label),size_guidance={'scalars':0}).Reload().Scalars('updates/lr_QK_tail')
            assert len(lr)==n and abs(lr[99].value/0.48-float(policies[0]['Q'][1][j,0,0]))<1e-4
            assert abs(lr[100].value/0.48-float(policies[1]['Q'][1][j,0,0]))<1e-4
    stage(out,local_logs)
    dump(out/'conditions.json',dict(seed=key,steps=n,batch=N,targets=n*N,tags=TAGS,initial_match=ckerr,reload_error=err,
         params=sha(out/'final.pt'),scores=sha(out/'scores.npz'),seconds=time.time()-start))
    note(key,'done',n,'seconds',time.time()-start)
def run(folder,smoke):
    d=WORK/folder;d.mkdir();seed(17510)
    src=WORK/'wordsWarm1'
    j=next(x for x in json.load(open(src/'result.json'))['all'] if x['rep']=='fixed')['accepted']['row']
    path=src/'fixed/accepted.pt';z=torch.load(path,map_location='cuda',weights_only=False)
    assert z['source']==sha(WORK/'field2/bank.npz')
    par={k:x[j] for k,x in z['model'].items()}
    tr=Table('fixed','train');ts=Table('fixed','test');board=ts.panel(17240,nc=NC,each=EACH)
    check(par,tr,d/'smoke')
    with np.load(WORK/'wordsFixed1/test_cases.npz') as ref:
        assert all(np.array_equal(v.cpu().numpy(),ref[k]) for k,v in board.items())
    dump(d/'start.json',dict(src=sha(Path(__file__)),tags=TAGS,public=sha(path),choice=j,device=torch.cuda.get_device_name()))
    if smoke:
        trial(d/'small',par,tr,ts,board,17511,104);return
    for k in range(17521,17529):trial(d/str(k),par,tr,ts,board,k,1000)
    dump(d/'done.json',dict(steps=1000,targets=N*1000,trials=8,tags=TAGS))
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
