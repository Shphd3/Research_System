"""A11. Export a frozen trained nested model for offline use and independent numerical checks."""
import sys, json, base64
from pathlib import Path
import numpy as np
import torch
from util import ROOT,HERE,sha,seal,save
from real_results import verify
from transfer import create


def frozen():
    key=json.load(open(HERE/'recipes/s42.json'))['queues'][0][4]
    p=ROOT/'s42_nested101'
    d=ROOT/'corpus_alias_nested101'
    verify(p);verify(d)
    f=p/('s2101_'+key)
    met=json.load(open(f/'metrics.json'))
    ck=f/'final.pt'
    assert sha(ck)==met['checkpoint']['sha256'] and met['params']==547895
    payload=torch.load(ck,map_location='cpu',weights_only=False)
    model=create(**payload['config']['arch']).eval()
    model.load_state_dict(payload['model'])
    assert sum(v.numel() for v in model.parameters())==met['params']
    assert payload['tokens']==65536*35*2
    assert model.lm_head.weight is model.tok_emb.weight
    assert model.innovation_content=='event' and model.innovation_gate=='exp'
    words=json.load(open(d/'vocab.json'))
    docs=np.load(d/'dev.npy').astype(np.int64)
    # First pair in the existing intervention viewer. Only use the prefix here.
    sample=json.load(open(sys.argv[2]+'/nested_cases.json'))['101']['records']
    prompt=[1]+sample[0]['x']
    assert prompt==docs[sample[0]['row'],:34].tolist() and len(prompt)==34
    assert words[prompt[31]]=='emblem'
    metadata=dict(sha=sha(ck),tokens=met['budget'],params=met['params'],arm=key,seed=2101,
                 world=101,words=words,prompt=prompt)
    return model,docs,metadata


def weights(model):
    def pack(t):
        z=t.detach().cpu().numpy().astype('<f4')
        assert np.isfinite(z).all()
        return dict(shape=list(z.shape),data=base64.b64encode(z.tobytes()).decode('ascii'))
    table={n:pack(t) for n,t in model.state_dict().items() if n!='lm_head.weight'}
    assert sum(int(np.prod(z['shape'])) for z in table.values())==547895
    return table


@torch.inference_mode()
def result(model,ids,over):
    x=torch.tensor([ids],dtype=torch.long)
    common,full,z=model.traces(x)
    c=1-z['r'][0,-1,0]
    assert c>1.e-6
    q=z['r'][0,-1,1:]/c
    assert abs(q.sum().item()-1)<.0001
    def final(parts):
        return model.distribution(parts,x,torch.tensor([len(ids)-1]))[0,0]
    if over is not None:
        # Force only q at the final token. Encode and read from the original hidden states.
        logits=model.lm_head(model.encode(x)[:,-1])
        r=z['r'][:,-1].clone()
        r[0,1:]=c*torch.tensor(over)
        changed=model.revise(logits,z['u'][:,-1],r)
        lp=full[0].clone()
        lp[:,-1]=changed.log_softmax(-1)
        full=(lp,full[1],full[2])
    return dict(ids=ids,override=over,probability=final(full).tolist(),q=q.tolist(),c=float(c),
                write=z['weight'][0].tolist(),base=common[0][0,-1].exp().tolist(),gate=common[1][0,-1].tolist())


def reference(out):
    m,docs,meta=frozen()
    out.mkdir()
    save(out/'weights.json',weights(m));save(out/'meta.json',meta)
    ids=meta['prompt']
    rng=np.random.default_rng(1053)
    cand=[ids[:k] for k in [1,2,8,17,31,34]]
    cand+= [[1]+[18]*34, [2]*3, [1,4,5,8,4,5,8,4,5,8]]
    cand+=[rng.integers(116,size=k).tolist() for k in [1,2,8,17,31,34,35]*2]
    cand+=[list(map(int,r[:34])) for r in docs[rng.choice(len(docs),8,replace=False)]]
    aliases=[18,19]+list(range(102,116))
    for a in aliases:
        for swap in [0,1]:
            before=ids.copy();before[31]=a
            if swap:before[15],before[27]=before[27],before[15]
            cand.append(before)
    ref=[result(m,z,None) for z in cand]
    for a in [18,19,108,102]:
        b=ids.copy();b[31]=a
        ref.append(result(m,ids,result(m,b,None)['q']))
    for over in [[.25]*4,[1.,0.,0.,0.],[-.1,.55,.65,-.1]]:
        for z in [cand[3],cand[6],ids,cand[-1]]:
            ref.append(result(m,z,over))
    save(out/'pytorch.json',ref)
    import shutil
    shutil.copy(__file__,out)
    print(len(ref),meta['sha'],meta['params'])
    seal(out,dict(examples=len(ref),checkpoint=meta['sha'],mode='fp32 CPU'))


def page(dest):
    data=ROOT/'a11'
    verify(data)
    p=(HERE/'playground_template.html').read_text()
    for k,s in [('META', (data/'meta.json').read_text()),('WEIGHTS',(data/'weights.json').read_text()),
                ('ENGINE',(HERE/'nested_engine.js').read_text())]:
        assert p.count('INLINE_'+k)==1 and '</script' not in s.lower()
        p=p.replace('INLINE_'+k,s)
    (dest/'playground.html').write_text(p)
    print(len(p),sha(dest/'playground.html'))


if __name__=='__main__':
    if sys.argv[1]=='reference':reference(ROOT/'a11')
    elif sys.argv[1]=='page':page(Path(sys.argv[2]))
    else:raise ValueError(sys.argv[1])

