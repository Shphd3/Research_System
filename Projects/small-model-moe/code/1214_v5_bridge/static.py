"""Frozen PopQA replication. One GPU. All new Gram matrices are parameter gradients."""
from pathlib import Path
import sys,os,time,gc,hashlib,json,traceback
from contextlib import ExitStack
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'1214_evidence_gradient'))
from panel import SRC,OLD,CONFIG,records,dump,sha
from collect import capture,parts,note,score,PAD,gram
from runtime import FrozenLM,make_batch,gradient_rows
from qualify import qualify
from measure import measure_a
root=Path(os.environ['WORK'])
names=('a0_05b','a0_19b','a0_37b','qwen06','qwen8')
def writejl(path,rows):
    with path.open('x') as f:
        for x in rows:print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=f)
def capture_readout(model,layers,rows,verify=False):
    data={}
    with ExitStack() as stack:
        for k in layers:
            for b,module in enumerate(model.projections(k)):
                if verify:
                    module.weight.requires_grad_(True)
                    stack.callback(module.weight.requires_grad_,False)
                def hook(module,inputs,out,key=(k,b)):
                    out.requires_grad_(True)
                    data[key]=(inputs[0].detach(),out)
                stack.callback(module.register_forward_hook(hook).remove)
        batch=make_batch(rows,PAD)
        idx=batch['index']
        logits=model.logits(batch)
        gap=logits[idx,batch['targets']]-logits[idx,batch['distractor_id']]
        keys=[(k,b) for k in layers for b in range(3)]
        grads=dict(zip(keys,torch.autograd.grad(gap.sum(),[data[key][1] for key in keys],retain_graph=verify)))
        if verify:
            exact=torch.autograd.grad(gap.sum(),[model.projections(k)[b].weight for k,b in keys])
        fac={}
        errs=[]
        for k in layers:
            a=data[k,0][0]
            fac[k]=(a.cpu(),*[grads[k,b].detach().cpu() for b in range(3)])
            if verify:
                for b in range(3):
                    g=torch.bmm(grads[k,b].transpose(1,2).float(),a.float()).sum(0)
                    err=float((exact[keys.index((k,b))].float()-g).norm()/g.norm().clamp(min=1e-12))
                    errs.append(err);assert err<.02,errs
        return gap.detach(),fac,errs

def gram_margin(factors,n,path):
    """Compute exact h Gram by slabs. Keep factors in GPU until each layer finishes."""
    out={}
    d=factors[0][0].size(-1)
    for i,name in enumerate('QKV',1):
        m=factors[0][i].size(-1)
        g=torch.zeros((n,n),device='cuda',dtype=torch.float64)
        for a in range(0,m,1048576//d):
            b=min(m,a+1048576//d)
            x=torch.cat([torch.bmm(f[i][:,:,a:b].transpose(1,2).float(),f[0].float()).flatten(1) for f in factors],0)
            for j in range(0,x.size(1),262144):
                z=x[:,j:j+262144].contiguous()
                g+=(z@z.T).double()
            del x,z
        out[name]=g.cpu().numpy()
        assert np.isfinite(out[name]).all() and (out[name].diagonal()>0).all()
    np.savez_compressed(path,**out)

def variants(rows,tests):
    tok=Tokenizer.from_file(str(Path(CONFIG['tokenizer'])/'tokenizer.json'))
    def enc(s):return tok.encode(s,add_special_tokens=False).ids
    raw=[json.loads(t) for t in (OLD/'panel/panel.jsonl').read_text().splitlines()]
    book={(x['line'],x['kind'],x['changed']):x for x in rows+tests}
    bank=[r for r in rows if r['kind']=='qa' and r['split'] in ('common_fit','common_eval','tail_fit','tail_eval')]
    out=[]
    for x in bank:
        line=x['line']
        r=raw[line-1];d=r['competitor'];t=r['target']
        # Neutral control: change only the other passage's answer. Prefer same token length.
        opts=[s for s in bank if s['stratum']==x['stratum'] and s['split']==x['split'] and s['group']!=x['group'] and s['target_id'] not in (x['target_id'],x['distractor_id'])]
        alt=next((y for y in opts if len(enc(' '+y['answer']))==len(enc(' '+x['other']))),opts[0])['answer']
        lo,hi=d['span'];new=d['sentence'][:lo]+alt+d['sentence'][hi:]
        orig=x['prompt'];neutral=orig.replace(d['sentence'],new,1)
        assert orig!=neutral and t['sentence'] in neutral
        for mode,prompt in [('orig',orig),('swap',book[line,'qa',True]['prompt']),('neutral',neutral)]:
            ids=enc(prompt)
            for val,phrase in enumerate([x['answer'],x['other']]):
                seq=enc(prompt+' '+phrase)
                assert seq[:len(ids)]==ids
                n=len(seq)-len(ids)
                out.append(dict(line=line,mode=mode,cand=val,ids=seq[:-1],target=seq[len(ids):],
                      n=n,samepos=len(ids)==len(x['ids']),new=alt if mode=='neutral' else ''))
    return out
@torch.no_grad()
def full_answer(model,seq,dest,small=24):
    seq=sorted(seq,key=lambda z:len(z['ids']))
    for batch in parts(seq,small):
        ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(t['ids']) for t in batch],batch_first=True,padding_value=PAD).cuda()
        if model.spec['kind']=='qwen':
            h=model.model.model(input_ids=ids,use_cache=False).last_hidden_state
        else:_,h=model.model.forward_features(ids)
        selected=torch.cat([h[i,len(x['ids'])-x['n']:len(x['ids'])] for i,x in enumerate(batch)])
        y=torch.tensor([v for r in batch for v in r['target']],device='cuda')
        l=F.cross_entropy(F.linear(selected,model.weight).float(),y,reduction='none').cpu().tolist()
        i=0
        for r in batch:
            ll=l[i:i+r['n']];r.update(loss=sum(ll),first=ll[0]);i+=r['n']
            del r['ids']
        assert i==len(l)
    writejl(dest/'answer.jsonl',seq)

def collect(name,dest):
    start=time.time()
    device=torch.cuda.get_device_name()
    note(name,device)
    torch.manual_seed(1214);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    rows,tests,info=records(name)
    spec=CONFIG['checkpoints'][name];layers=spec['layers']
    dest.mkdir(parents=True)
    info.update(model=name,spec=spec,device=device,torch=str(torch.__version__),pid=os.getpid(),
          sources={str(x):sha(x) for x in [Path(__file__),HERE/'env.sh',SRC/'runtime.py',SRC/'qualify.py',
           SRC/'measure.py',SRC/'config.json',SRC/'overlap_metrics.py',HERE.parent/'1214_evidence_gradient/collect.py',
           HERE.parent/'1214_evidence_gradient/panel.py',SRC.parent/'1210_frozen_context_kv/native.py']})
    dump(dest/'setup.json',info)
    model=FrozenLM(CONFIG,spec)
    checks={}
    for k in layers:
        old=OLD/'models'/name/f'L{k}';d=dest/f'L{k}';d.mkdir()
        with np.load(old/'gradient_gram.npz') as ref:
            for key in ['fact','stratum','split','group','order']:
                assert [z[key] for z in rows[:len(ref['gram'])]]==ref[key].tolist(),key
        pair=[z for z in rows if z['kind']=='qa' and z['fact']=='4037342']
        checks[k]=qualify(model,k,pair,PAD)
        dump(d/'qualification.json',checks[k])
        note(name,k,'qualified',checks[k]['pass'],checks[k]['grad_vs_autograd_relative_error_q_k_v'])
        assert checks[k]['pass']
    for target in ('nll','margin'):
        subset=rows if target=='nll' else [x for x in rows if x['kind']=='qa' or (x['kind']=='copy' and x['split']=='common_fit')]
        store={k:[] for k in layers}
        for j,part in enumerate(parts(subset,8)):
            if target=='nll':
                logits,f=capture(model,layers,part);score(part,logits)
            else:
                gap,f,errors=capture_readout(model,layers,part,j==0)
                if j==0:dump(dest/'margin_gradient_errors.json',errors)
                for x,g in zip(part,gap.tolist()):x['margin']=g
            for k in layers:store[k].append(f[k])
            if j%50==0:note(name,target,j)
        for k in layers:
            ref=OLD/'models'/name/f'L{k}';d=dest/f'L{k}'
            data=store.pop(k)
            dev=[tuple(a.cuda() for a in z) for z in data]
            if target=='nll':
                old_nll=np.load(ref/'gradient_gram.npz')['fitted_nll']
                checks[k]['max_nll_difference']=float(np.max(np.abs(old_nll-[z['nll'] for z in rows[:len(old_nll)]])))
                gram(dev,len(rows),checks[k],ref,d)
            else:
                gram_margin(dev,len(subset),d/'margin.npz')
                dump(d/'margin_index.json',[x['gid'] for x in subset])
            del data,dev
            gc.collect();torch.cuda.empty_cache()
    writejl(dest/'rows.jsonl',rows)
    select=[r for r in tests if r['selected'] and r['kind'] in ('qa','copy')]
    with torch.no_grad():
        for part in parts(sorted(select,key=lambda r:len(r['ids'])),20):
            score(part,model.logits(make_batch(part,PAD)))
    writejl(dest/'probes.jsonl',select)
    note(name,'answer')
    full_answer(model,variants(rows,tests),dest,24 if name!='qwen8' else 14)
    tok=Tokenizer.from_file(str(Path(CONFIG['tokenizer'])/'tokenizer.json'))
    # Copy reference: positive K at copied target's first token in the local instruction.
    for k in layers:
        for kind in ['qa','copy']:
            c=[x.copy() for x in rows if x['kind']==kind and x['split']=='common_fit']
            if kind=='copy':
                for x in c:
                    pre=x['prompt'].rsplit(' '+x['answer']+'\nAnswer:',1)[0]
                    i=len(tok.encode(pre,add_special_tokens=False).ids)
                    assert x['ids'][i]==x['target_id']
                    x['evidence']=[i]
            tail=[x for x in rows if x['kind']=='qa' and x['split']=='tail_eval']
            d=dest/f'L{k}'/kind; d.mkdir()
            measure_a(model,k,c,tail,8,PAD,CONFIG['analysis'],12140+k,d)
    dump(dest/'complete.json',dict(seconds=time.time()-start,peak_bytes=torch.cuda.max_memory_allocated(),
             finished=time.strftime('%FT%T',time.gmtime()),files={str(f.relative_to(dest)):sha(f) for f in dest.rglob('*') if f.is_file()}))
    note(name,'done',time.time()-start)
if __name__=='__main__':
    # Independent processes are launched by run_static.sh to release all model buffers.
    collect(sys.argv[1],root/sys.argv[2]/sys.argv[1])
