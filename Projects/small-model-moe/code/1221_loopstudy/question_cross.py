"""S5r. 2 x 2 prompts (context name x question name) and 2 x 2 reads (question x depth)."""
from engine import *
A=['person','craft','item','vehicle']
B=['professional','transport','artwork','ride']
def generate(o):
    rows=json.load(open(o/'questions.json'))
    alt=[]
    for r in rows:
        z=r.copy()
        prefix,q=z['text'].rsplit('. The ',1)
        for j in r['cats']:
            assert prefix.count(' '+A[j]+' ')==1
            prefix=prefix.replace(' '+A[j]+' ',' '+B[j]+' ')
        z['text']=prefix+'. The '+q
        z['ids']=enc(z['text'])
        assert len(z['ids'])==len(r['ids']) and sum(int(b!=c) for b,c in zip(r['ids'],z['ids']))==2
        alt.append(z)
    panel=rows+alt
    assert len({r['text'] for r in panel})==4096
    (o/'cross.json').write_text(json.dumps(panel))
    print(rows[0]['text'],alt[0]['text'])
def replay(net,f,part,labels,verify):
    p=from_part(net,f,part,verify)
    ix=torch.arange(len(part),device='cuda')^1
    assert torch.equal(p.idx[ix],p.idx)
    hs=dict(A=p.h8,B=p.states()['B'])
    for t in [7,8]:
        alt=native_sdpa(p.q[t][ix],p.k,p.v,p.m8)
        hs['W'+str(t)]=p.after_read(alt)
        neutral=native_sdpa((p.q[t][ix]+p.q[t])*.5,p.k,p.v,p.m8)
        hs['N'+str(t)]=p.after_read(neutral)
        if verify:
            assert (native_sdpa(p.q[t],p.k,p.v,p.m8)-(p.r7 if t==7 else p.r8)).abs().mean()<.0001
    post=p.finish_many(hs)
    d={}
    for k,h in post.items():
        logits=p.logits(h)[:,0]
        d[k]=logits[:,labels]-logits.logsumexp(-1)[:,None,None]
    return npdict(d)
@torch.inference_mode()
def run(o,cases):
    panel=json.load(open(o/'cross.json'));labels=gpu(json.load(open(o/'labels.json'))['labels'])
    setup()
    for case in cases:
        dest=o/f'cross_{case}.npz'
        if dest.exists():continue
        clock=time.time();net,f=start(case)
        chunks=[replay(net,f,panel[i:i+128],labels,i==0) for i in range(0,len(panel),128)]
        out=merge(dest,chunks)
        prior=np.load(o/f'ask_{case}.npz')
        err=max(np.abs(out[k][:2048]-prior[k2]).mean() for k,k2 in [('A','A'),('B','B'),('W8','q8')])
        print(case,'drift',err,round(time.time()-clock,1),flush=True)
        assert err<1e-4
        del net,f
if __name__=='__main__':
    if len(sys.argv)==2:generate(Path(sys.argv[1]))
    else:run(Path(sys.argv[1]),sys.argv[2:])
