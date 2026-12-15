"""Same learning rate factorial in native Qwen3. Reuse the fully split tail path as a shared tail-only counterfactual."""
from mixed import *

def endpoint_rows():
    positions=arrays('hold')['end_windows'][128:640];assert len(np.unique(positions))==512
    x=data('hold')
    rows=[dict(ids=x[i-128:i].tolist(),query=127,target_id=int(x[i]),distractor_id=0,
               evidence=[0],distractor=[0],group=str(i),source='hold',kind='text_test') for i in positions]
    return rows,positions

def branch_check(e,db,spec,seedno):
    idx=make_stream(seedno,db)[0]
    pp,rule=init(e,spec)
    z,_,_=step(e,pp,rule,idx)
    q=e.lossgrad(idx[12:],e.empty())[1]
    err={b:float(torch.norm(z[1][b][3]+.0016*4/16*q[b][0])/torch.norm(z[1][b][3])) for b in 'QKV'}
    assert max(err.values())<.001
    for b in 'QKV':
        for j in range(4):
            assert (b in RULES[spec[j][0]]) != torch.equal(z[0][b][j],z[1][b][j])
    return err

def compare(e,ev,d,db,spec,k,orig):
    public=[];nat=[]
    arm=3
    for t in POINTS:
        if not t:pp,_=init(e,spec)
        else:
            state=torch.load(d/('final.pt' if t==T else f'step{t}.pt'),map_location='cuda',weights_only=False)
            assert state['step']==t and state['settings']==spec and np.array_equal(state['indices'],orig['indices'])
            pp=recover(state['parameters'])
        tr={b:w[arm:arm+1] for b,w in pp[1].items()}
        unif={b:torch.cat([pp[0][b],tr[b]],0) for b in 'QKV'}
        # Tail-only serving shares the very trajectory used for the QKV tail. Shared controls must agree on both tasks.
        for b in 'QKV':
            for j in [0,4,5,6]:assert torch.equal(pp[0][b][j],pp[1][b][j])
        public.append(e.eval(db['common_test'],tr)[0][0])
        if t in (0,T):
            nat.append(ev.eval(np.arange(512),unif,8)[0])
            ce=e.eval(db['test'],tr)[0][0]
            err=float(np.max(np.abs(ce-orig['tail'][arm,t//20])))
            assert err<.0006,err
    q=np.stack(public);r=np.stack(nat,1)
    assert q.shape==(9,len(db['common_test'])) and r.shape==(8,2,512)
    assert np.max(np.abs(q[0]-orig['public'][arm,0]))<.0006
    assert np.max(np.abs(r[:,0]-r[0,0]))<.0006 and np.isfinite(r).all() and np.isfinite(q).all()
    np.savez_compressed(d/'transfer.npz',public=q,nat=r)
    dump(d/'transfer.json',dict(seed=k,sha=sha(d/'transfer.npz'),reloaded=[int(t) for t in POINTS],tail_error=err))

def run(folder,check=False):
    d=WORK/folder;d.mkdir();seed()
    rows,db,base,hashed=dataset()
    e=Native('qwen06',19,rows)
    text,positions=endpoint_rows();ev=Native('qwen06',19,text,model=e.ref)
    prev=WORK/'mixed2';info=json.load(open(prev/'index.json'))
    assert base==info['samples'] and all(np.array_equal(a,info['arrays'][k]) for k,a in db.items())
    selected=json.load(open(prev/'chosen.json'))
    assert selected['settings'][5]==['all',.0016,.0016]
    # shared here is .0016 uniform. unified is the earlier development-selected shared rate.
    RULES['shared']=''
    spec=[(a,.0016,.0016) for a in ('shared','QK','V','all')]+[tuple(q) for q in selected['settings'][:3]]
    assert spec[4:]==[('unified',.0008,.0008),('tuned',.0016,.0008),('weighted',.0008,.0002)]
    info.update(confirmed=sha(Path(__file__)),positions=positions.tolist(),previous=sha(prev/'chosen.json'),device=torch.cuda.get_device_name())
    dump(d/'index.json',info)
    dump(d/'chosen.json',dict(settings=spec+[('tail_only',.0016,.0016)],primary=selected['primary'],dev_gain=selected['dev_gain']))
    setup_smoke(e,d/'native');rcheck(e,db,d/'reload')
    err=branch_check(e,db,spec,14301)
    small=ev.smoke([0,20,100,300]);assert small['passed']
    dump(d/'start.json',dict(first=err,stream=small))
    if check:return
    for k in range(14301,14309):
        out=d/f'trial_{k}'
        z=group(e,db,hashed,spec,'test',k,out)
        compare(e,ev,out,db,spec,k,z)
    dump(d/'complete.json',dict(trials=8,fit=7,derived=1,train=16*T,transfer=512))
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
