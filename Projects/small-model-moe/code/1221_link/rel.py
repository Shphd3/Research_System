"""Matched contexts for fixed V6 checkpoints, no base-model updates."""
import itertools, random, os, time, json, re
from pathlib import Path
import torch
import numpy as np
from tokenizers import Tokenizer
from model import unit_rms,causal_mask,softcap_sdpa,native_sdpa
from v6score import load_net
from torch.nn import functional as F
from panel import NAMES,COLORS,ITEMS
out=Path(os.environ['OUT'])
tok=Tokenizer.from_file(os.environ['B']+'/hrj/gpt2-tokenizer.json')
def ids(t):return tok.encode(t,add_special_tokens=False).ids
item_id=[ids(' '+w)[0] for w in ITEMS]
assert all(len(ids(' '+w))==1 for w in ITEMS)
def panel():
    r=random.Random(122122)
    persons=[n for n in NAMES if len(ids(n))==len(ids(' '+n))==1]
    pairs=list(itertools.combinations(persons,2));r.shuffle(pairs)
    pool=[pairs[:len(pairs)//2],pairs[len(pairs)//2:]]
    for style,(place,word) in enumerate([('office','password'),('lab','code')]):
        for g in range(320):
            p=list(r.choice(pool[int(g>=192)]));r.shuffle(p)
            aux=r.sample([x for x in persons if x not in p],2)
            colors=r.sample(COLORS,4);names=r.sample(ITEMS,2)
            o,v,w=[r.sample([0,1],2) for _ in range(3)]
            for k,i,a,b,u in itertools.product(range(2),repeat=5):
                lines=[f'{aux[j]} works in the {colors[2+(j^u)]} {place}.' for j in o]
                lines.extend(f'{p[j]} works in the {colors[j^a]} {place}.' for j in v)
                def stmt(j):
                    who=('the '+colors[j]) if k else (p[j^a]+"'s")
                    return f'The {word} for {who} {place} is the {names[j^b]}.'
                lines.extend(stmt(j) for j in w)
                q=f"The {word} for {p[i]}'s {place} is the"
                text=' '.join(lines)+'\n'+q
                single=stmt(i^a)+'\n'+q
                seq=ids(text);ans=i^a^b
                labels=[ids(' '+n)[0] for n in names]
                assert seq+[labels[ans]]==ids(text+' '+names[ans])
                assert labels[ans] in seq and seq.count(labels[ans])==1 and seq.count(labels[1-ans])==1
                # Independent inversion of the named facts and the question.
                subject=q.split(' for ')[1].split(' is')[0]
                if k:
                    current=dict(re.findall(r"(\w+) works in (the \w+ \w+)\.",text))
                    subject=current[subject.split("'")[0]]
                got=dict(re.findall(r"The \w+ for (.+?) is the (\w+)\.", text))[subject]
                assert names[ans]==got
                yield dict(style=style,g=g,k=k+1,i=i,a=a,b=b,u=u,text=text,ids=seq,
                           single=ids(single),labels=labels,ans=ans,target=ITEMS.index(got))
def check(rows):
    assert len(rows)==20480
    for s in [0,1]:
        part=rows[s*10240:(s+1)*10240]
        assert len(set(len(r['ids']) for r in part))==1
        for j,r in enumerate(part):
            d=part[j^16]
            assert d['ans']==r['ans'] and d['text'].split('\n')[1]==r['text'].split('\n')[1]
            assert [d['ids'].index(y) for y in d['labels']]==[r['ids'].index(y) for y in r['labels']]
            if r['k']==2:
                assert part[j^4]['text'].split('. ')[4:]==r['text'].split('. ')[4:]
                assert part[j^4]['ans']!=r['ans']
            assert part[j^1]['ans']==r['ans']
        print('matched',s,len(part),len(part[0]['ids']),flush=True)
def generated():
    rows=list(panel());check(rows)
    with (out/'relations.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    return rows

# Copied from 1219_loop/model.py, retaining query states for intervention.
def capture(self, ids):
    batch, length = ids.shape
    x = self.emb(ids)
    cos, sin = self.cos[:, :, :length], self.sin[:, :, :length]
    sources = [unit_rms(x)]
    history = [x[:, -1:].clone()]
    local_mask = causal_mask(length, ids.device, self.swa_window)
    xn = self.n1[0](x)
    q0 = self._proj_q(xn, cos, sin, self.attn0_wq, 0, -1)
    k0, v0 = self._proj_kv(xn, cos, sin, self.attn0_wk, self.attn0_wv, 0, -1)
    y0 = self.attend(0, q0, k0, v0, local_mask, self.swa_window, softcap_sdpa)
    y0 = self.yn_src(y0).transpose(1, 2).reshape(batch, length, self.d_attn)
    x = x + self.attn0_wo(y0 * self.og_l0(xn).to(y0.dtype))
    x = x + self.ffn(self.n2[0](x), 0, self.shared_stage_map[0])
    sources.append(unit_rms(x)); history.append(x[:, -1:].clone())

    k_cur, v_fused = k0, v0
    raw_slots = [v0]
    for loop in range(1, self.n_loops):
        block = self.body_layer_map[loop - 1]
        mix = self.tok_mixer_attn(loop, sources)
        xn = self.n1[loop](x + self.tokmix_alpha_attn[loop].to(x.dtype) * mix)
        q = self._proj_q(xn, cos, sin, self.body_wq[block], loop, block)
        if loop in self.ref_set:
            k_cur, latest = self._proj_kv(xn, cos, sin, self.body_wk[block], self.body_wv[block], loop, block)
            if self.arm == "v6" or self.fusion_transform is not None:
                raw_slots.append(latest)
            gates = None
            v_fused = latest
            if self.arm == "v6":
                count = len(raw_slots)
                gate_logits = self.slot_gates[count - 2](xn).view(batch, length, self.hkv, count)
                gates = gate_logits.softmax(-1).permute(0, 2, 1, 3).to(latest.dtype)
                v_fused = sum(gates[..., i:i + 1] * value for i, value in enumerate(raw_slots))
            if self.fusion_transform is not None:
                v_fused = self.fusion_transform(loop, v0, tuple(raw_slots), gates, v_fused)

        window = self.swa_window if loop in self.swa_loops else None
        mask = local_mask if window is not None else None
        values = torch.cat((v0, v_fused), dim=-1)
        y_raw, y_src = self.attend(loop, q, k_cur, values, mask, window).split(self.dh, dim=-1)
        y_raw, y_src = self.yn_raw(y_raw), self.yn_src(y_src)
        gate = self.q_gates[loop - 1](xn).sigmoid().transpose(1, 2).unsqueeze(-1).to(y_raw.dtype)
        raw = (gate * y_raw).transpose(1, 2).reshape(batch, length, self.d_attn)
        src = ((1 - gate) * y_src).transpose(1, 2).reshape(batch, length, self.d_attn)
        src = src * self.og_body[block](xn).to(src.dtype)
        x = x + self.body_wo[block](src + self.raw_scale[loop - 1].to(raw.dtype) * raw)

        mix = self.tok_mixer_ffn(loop, sources)
        xf = self.n2[loop](x + self.tokmix_alpha_ffn[loop].to(x.dtype) * mix)
        x = x + self.ffn(xf, loop, self.shared_stage_map[loop])
        sources.append(unit_rms(x)); history.append(x[:, -1:].clone())
    return history,k_cur,values
def last(net,states,k,v,t):
    """Only the final query is needed because there are no further KV writes."""
    x=states[-1]; src=[unit_rms(z) for z in states]
    assert len(src)==t+1 and t not in net.ref_set
    n=k.size(2); assert n<=256
    cos,sin=net.cos[:,:,n-1:n],net.sin[:,:,n-1:n]
    b=net.body_layer_map[t-1]
    xn=net.n1[t](x+net.tokmix_alpha_attn[t]*net.tok_mixer_attn(t,src))
    q=net._proj_q(xn,cos,sin,net.body_wq[b],t,b)
    ys=native_sdpa(q,k,v,torch.ones(1,n,device=k.device,dtype=torch.bool))
    y0,y1=ys.split(net.dh,-1)
    g=net.q_gates[t-1](xn).sigmoid().transpose(1,2).unsqueeze(-1)
    def flatten(y):return y.transpose(1,2).reshape(len(x),1,net.d_attn)
    y=flatten((1-g)*net.yn_src(y1))*net.og_body[b](xn)+flatten(g*net.yn_raw(y0))*net.raw_scale[t-1]
    x=x+net.body_wo[b](y)
    xf=net.n2[t](x+net.tokmix_alpha_ffn[t]*net.tok_mixer_ffn(t,src))
    return x+net.ffn(xf,t,net.shared_stage_map[t])
def gather(net,x,labels,answer):
    logits=net.head(net.nf(x))[:,0]
    return torch.cat((logits.gather(1,labels),F.cross_entropy(logits,answer,reduction='none')[:,None]),1)
def tensor(part,key):return torch.tensor([r[key] for r in part],device='cuda')
@torch.inference_mode()
def run(rows,arm):
    net=load_net(Path(os.environ['W'])/('run_'+arm)/'weights_030518.pt')
    assert net.checkpoint_step==30518 and net.arm==('v6' if arm=='full' else 'latest') and net.ref_set=={1,2,4,6}
    for style in range(2):
        hs=[];y=[];single=[];clock=time.time()
        data=rows[style*10240:(style+1)*10240]
        for start in range(0,10240,128):
            part=data[start:start+128]
            ids0=tensor(part,'ids');lab=tensor(part,'labels')
            ans=lab.gather(1,tensor(part,'ans')[:,None]).flatten()
            h,k,v=capture(net,ids0)
            hs.append(torch.cat(h[1:],1).cpu().numpy())
            if start==0:
                ref=net(ids0)[:,-1].gather(1,lab)
                assert (ref-gather(net,h[-1],lab,ans)[:,:2]).abs().max()<.001
            if start<192*32:continue
            if start==192*32:
                ref=gather(net,h[-1],lab,ans)
                gap=(ref-gather(net,last(net,h[:-1],k,v,9),lab,ans)).abs().max().item()
                print('L9 native vs query-only max gap',gap,flush=True)
                assert gap<.001
            # Same last-position replay for baseline and interventions.
            r=h[:8]
            h7=last(net,r,k,v,7)
            h8=last(net,r+[h7],k,v,8)
            idx=torch.arange(len(ids0),device='cuda')
            def calc(x7,x8):
                return gather(net,last(net,r+[x7,x8],k,v,9),lab,ans)
            base=calc(h7,h8)
            assert torch.equal(base,calc(h7,h8[idx]))
            z=[base,calc(h7,h8[idx^4]),calc(h7,h8[idx^2]),calc(h7,h8[idx^1]),
               calc(h7,h7),calc(r[-1],last(net,r+[r[-1]],k,v,8)),calc(r[-1],r[-1]),
               gather(net,h[-1],lab,ans)]
            y.append(torch.stack(z,1).cpu().numpy())
            # Single fact controls deduplicate identical copies (u and two query choices).
            ranks=[j for j,r0 in enumerate(part) if r0['k']==1 and r0['u']==0 and r0['a']==0]
            hh,_,_=capture(net,tensor([part[j] for j in ranks],'single'))
            single.append(gather(net,hh[-1],lab[ranks],ans[ranks]).cpu().numpy())
        hs=np.concatenate(hs);y=np.concatenate(y);single=np.concatenate(single)
        assert all(np.isfinite(z).all() for z in (y,hs,single))
        np.savez(out/f'b_{arm}_{style}.npz',h=hs,y=y,single=single,
                 methods=np.array(['base','a','b','u','skip8','skip7','skip78','native']))
        print(arm,style,hs.shape,y.shape,single.shape,'max full-replay gap',np.max(abs(y[:,0]-y[:,-1])),time.time()-clock,flush=True)
if __name__=='__main__':
    import sys
    torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    if sys.argv[1]=='panel':generated()
    else:
        rows=[json.loads(z) for z in (out/'relations.jsonl').read_text().splitlines()]
        check(rows)
        for arm in ('full','latest'):run(rows,arm)
