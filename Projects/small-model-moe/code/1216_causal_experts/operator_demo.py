"""Replay two held-out documents and toggle just the write state or the readout."""
from util import *
from real_results import verify
from confirm import restore
import torch
@torch.inference_mode()
def demo():
    tag='s14_w31'
    name='s2031_risk_all_10_operator_gated_both_unit_4_128_gridpast1'
    source=ROOT/'corpus_badge31'
    run=ROOT/tag/name
    audit=ROOT/(tag+'_eval_badge')
    for folder in [source,run.parent,audit]:verify(folder)
    a=np.load(audit/(name+'_factors.npz'))
    x=np.load(source/'eval.npy')[:2,:34]
    assert np.array_equal(np.sort(x[0]),np.sort(x[1]))
    assert (np.flatnonzero(x[0]!=x[1])==[9,21]).all()
    vocab=json.load(open(source/'vocab.json'));truth=json.load(open(source/'truth.json'))
    # Two real test items plus one all-regular version. A flag variant changes only word 31.
    z=np.vstack((x,x[:1]))
    z[2,9]=vocab.index(truth['profession_tools']['musician'][0])
    y=z.copy();y[:,31]=vocab.index('flag')
    inp=torch.tensor(np.vstack([z,y]),dtype=torch.long,device='cuda')
    m=restore(run)
    assert m.salient_experts==4
    traces=[]
    hook=m.lm_head.register_forward_hook(lambda m,a,v:traces.append(v.float()))
    try:base,rev,info=m.traces(inp)
    finally:hook.remove()
    t=33
    u=info['u'][:,t];r=info['r'][:,t]
    tok=inp[:,-1].new_full((len(inp),),t)
    mass=r[:,1:].sum(1,keepdim=True)
    swap=torch.tensor([1,0,0,4,3,3],device='cuda')
    other=torch.arange(6,device='cuda').roll(3)
    assert torch.all(inp[other,:31]==inp[:,:31]) and torch.all(inp[other,31]!=inp[:,31])
    q=r[other,1:]
    transplanted=torch.cat([r[:,:1],mass*q/q.sum(-1,keepdim=True)],-1)
    uniform=torch.cat([r[:,:1],(mass/4).expand(-1,4)],-1)
    off=torch.zeros_like(r);off[:,0]=1
    def replay(g,write):
        torch.testing.assert_close(g.sum(-1),torch.ones_like(g[:,0]))
        logits=m.revise(traces[0][:,t],write,g)
        words=base[0].clone()
        words[:,t]=logits.log_softmax(-1)
        return m.distribution((words,*base[1:]),inp,tok)[:,0]
    native=m.distribution(rev,inp,tok)[:,0]
    modes={'original':(r,u),'off':(off,u),'read':(transplanted,u),'write':(r,u[swap]),'mean':(uniform,u)}
    for j in range(1,5):
        forced=off.clone();forced[:,0]=r[:,0];forced[:,j]=mass[:,0]
        modes['only'+str(j)]=(forced,u)
    p={k:replay(*v) for k,v in modes.items()}
    torch.testing.assert_close(native,p['original'])
    out=[]
    for i,row in enumerate(inp.cpu().tolist()):
        query=vocab[row[31]]
        tools=[vocab[row[j]] for j in [9,15,21,27]]
        professions=[vocab[row[j]] for j in [6,12,18,24]]
        rare=[v for v,j in zip(tools,professions) if v not in truth['profession_tools'][j]]
        assert len(rare)==(0 if i%3==2 else 1)
        answer=truth[query+'_map'][rare[0]] if rare else truth['default_animals'][query]
        assert vocab.index(answer) not in row
        detail={}
        for label,d in p.items():
            lc=modes[label][0][i]
            detail[label]=dict(top=vocab[int(d[i].argmax())],prob=float(d[i].max()),target=float(d[i,vocab.index(answer)]),gate=lc.tolist())
            if i<2 and label in ('original','read','write'):
                k=label if label!='original' else 'raw'
                assert int(a[k][i])==int(d[i].argmax())
        out.append(dict(tools=tools,professions=professions,query=query,word=answer,exception=rare,
                        prefix=' '.join(vocab[j] for j in row[1:]).replace(' .','.').replace(' ,',','),
                        modes=detail,source=int(swap[i]),gamma=info['gamma'][i,[9,15,21,27]].tolist(),excess=info['excess'][i,[9,15,21,27]].tolist(),write=info['weight'][i,[9,15,21,27]].tolist()))
        print(i,tools[0],query,answer,[v['top'] for v in detail.values()],flush=True)
    dst=ROOT/'s14_example';dst.mkdir()
    save(dst/'demo.json',dict(case=name,stories=out,params=sum(p.numel() for p in m.parameters()),tools=truth['profession_tools'],
         a=float(m.query_write_a),b=float(m.query_write_b),lags=m.query_k.tolist(),
         origin='EVAL 0,1 with known tools; the regular instrument and flag variants are counterfactuals. FP32 truncated before answer.'))
    shutil.copy(HERE/'operator_demo.py',dst)
    seal(dst,dict(ckpt=sha(run/'final.pt'),audit=sha(audit/'manifest.json'),source=sha(source/'manifest.json')))
if __name__=='__main__':demo()
