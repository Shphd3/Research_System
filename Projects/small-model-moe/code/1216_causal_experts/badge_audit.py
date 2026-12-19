"""Report conditional error allocation and transplant the write and read factors independently."""
from util import *
from confirm import restore
from measure import datasets,evaluate
from real_results import dump,verify
import sys,torch

def reverse_query(data,meta,folder):
    v=json.load(open(folder/'vocab.json'));rules=json.load(open(folder/'truth.json'))
    assert rules['ans_pos']==34
    n=data.shape[0]
    x=data.clone()
    y=[]
    for row,z in zip(x.cpu().numpy(),meta.cpu().numpy()):
        q=v[row[31]]
        q2='flag' if q=='badge' else 'badge'
        task,t,unusual,regular=z
        if task==0:
            answer=rules['default_animals'][q2]
        else:
            tool=v[row[9+6*unusual]]
            answer=rules[q2+'_map'][tool]
        y.append([v.index(q2),v.index(answer)])
    tmp=torch.tensor(y,device=x.device)
    x[:,[31,34]]=tmp
    assert torch.all(x[:,34]!=data[:,34])
    return x

def summarize(answer,guess,idx):
    # The mask is always constant within a test pair.
    hit=guess==answer
    ok=hit[::2]&hit[1::2]
    res={}
    for label,which in [('all',idx>=0),('regular',idx==0),('badge',idx==1),('flag',idx==2),('odd',idx>0)]:
        assert np.array_equal(which[::2],which[1::2])
        res[label]=float(ok[which[::2]].mean())
        res[label+'_acc']=float(hit[which].mean())
    return res

@torch.no_grad()
def switches(m,pack,folder,batch=128):
    data,_,meta=pack
    rev=reverse_query(data,meta,folder)
    pieces={}
    def record(**kv):
        for name,x in kv.items():pieces.setdefault(name,[]).append(x)
    t=33
    for rows,alt,info in zip(data.split(batch),rev.split(batch),meta.split(batch)):
        x=rows[:,:-1]
        seq=alt[:,:-1]
        n=len(x);idx=torch.arange(n,device=x.device)
        assert n%2==0
        with torch.autocast('cuda',dtype=torch.bfloat16):
            # Keep the actual logits. A second log_softmax on log-probabilities
            # can break BF16 ties despite negligible changes to the distribution.
            captures=[]
            hook=m.lm_head.register_forward_hook(lambda mod,args,z:captures.append(z.float()))
            lean=hasattr(m,'lean_groups')
            try:
                if lean:revised,diag=m.traces(x)
                else:public,revised,diag=m.traces(x)
            finally:hook.remove()
            assert len(captures)==1
            if lean:
                # Hold the actual copy route fixed. Remove only the hidden correction.
                public=(m.lm_head(diag['h']).float().log_softmax(-1),*revised[1:])
                altr,altd=m.traces(seq)
            else:altpublic,altr,altd=m.traces(seq)
        def prob(s,t=t):return m.distribution(s,x,torch.full((n,),t,device=x.device,dtype=torch.long))[:,0]
        guess=prob(revised).argmax(-1)
        other=m.distribution(altr,seq,torch.full((n,),t,device=x.device,dtype=torch.long))[:,0].argmax(-1)
        uned=prob(public)
        src=captures[0]
        r=diag['r'][:,t]
        u=diag['u'][:,t]
        def use(activation,gate,gain=None,query=None,swap=False,skip=False):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                inp=diag['u'].clone();inp[:,t]=activation
                route=diag['r'].clone();route[:,t]=gate
                if hasattr(m,'study_u'):
                    if 'queries' in diag:
                        qs=diag['queries'].clone()
                        vs=diag['values'].clone()
                        if query is not None:qs[:,t]=query
                        if swap:vs[:,t]=vs[idx^1,t]
                        v=inp*route if skip else m.revise(inp,route,qs,vs)
                    elif 'gain' in diag:
                        weight=diag['gain'].clone()
                        if gain is not None:weight[:,t]=gain
                        v=m.correction(inp,route,weight)[0]
                    else:v=(inp.unflatten(-1,(m.study_experts,m.study_group_dim))*route[...,None]).flatten(-2)
                    scores=src+(v@m.study_u.T).float()
                elif lean:
                    h=diag['h']
                    scores=m.lm_head(h+m.revise(inp,route).to(h.dtype)).float()
                else:scores=m.revise(src,inp,route)
                lp=scores.log_softmax(-1)
                if activation is u and gate is r and gain is None and query is None and not swap and not skip:
                    assert torch.equal(lp[:,t],revised[0][:,t])
            return prob((lp,*public[1:])).argmax(-1)
        if lean or hasattr(m,'study_u'):
            uniform=r.mean(-1,keepdim=True);rolled=r.roll(1,-1)
        else:
            uniform=torch.cat([r[:,:1],r[:,1:].mean(-1,keepdim=True).expand_as(r[:,1:])],1)
            rolled=torch.cat([r[:,:1],r[:,1:].roll(1,-1)],1)
        other_gain=flat_gain=roll_gain=None
        if 'gain' in diag:
            other_gain=altd['gain'][:,t]
            plain_gain=diag['gain'][:,t]
            flat_gain=plain_gain.mean(-1,keepdim=True).expand_as(plain_gain)
            roll_gain=plain_gain.roll(1,-1)
            # Check the extra gain alone while holding the four block-wise weights fixed.
            same=other_gain/other_gain.sum(-1,keepdim=True).clamp_min(1.e-12)*plain_gain.sum(-1,keepdim=True)
            record(only_gain=use(u,r,same),only_block=use(u,altd['r'][:,t]),
                   gain_values=plain_gain,changed_gain=other_gain,only_flat=use(u,r,flat_gain))
            if getattr(m,'feature_mode',None) in ('relu','top16','top32'):
                # A transfer of all gains, matched in their raw total, need not preserve
                # the actual mass on active units. Hold sum(a_i g_i) fixed as well.
                activation=diag['features'][:,t]/plain_gain.clamp_min(1.e-20)
                before=diag['features'][:,t].sum(-1,keepdim=True)
                after=(activation*other_gain).sum(-1,keepdim=True)
                factor=torch.where(after>0,before/after.clamp_min(1.e-20),torch.ones_like(after))
                assert torch.allclose((activation*other_gain*factor).sum(-1,keepdim=True),before,atol=3.e-6,rtol=2.e-6)
                record(only_active=use(u,r,other_gain*factor),only_amount=use(u,r,plain_gain/factor.clamp_min(1.e-20)),
                       activated_before=before,activated_after=after)
        if lean:
            swapped=altd['r'][:,t]
            fixed=swapped/swapped.sum(-1,keepdim=True).clamp_min(1.e-12)*r.sum(-1,keepdim=True)
            record(same_total=use(u,fixed))
        if not lean and hasattr(m,'operator_a') and not hasattr(m,'study_u'):
            own=r[:,1:].sum(-1,keepdim=True)
            donor=altd['r'][:,t,1:]
            size=donor.sum(-1,keepdim=True)
            assert torch.all(size>0) and torch.all(own>0)
            swapped=torch.cat([r[:,:1],own*(donor/size)],-1)
            torch.testing.assert_close(swapped[:,1:].sum(-1),own[:,0],atol=1.e-5,rtol=1.e-5)
            record(same_total=use(u,swapped))
        aq=aqflat=aqroll=None
        if 'queries' in diag:
            aq=altd['queries'][:,t]
            q=diag['queries'][:,t]
            aqflat=torch.ones_like(q)/q.shape[-1]
            aqroll=q.roll(1,-1)
            # A nonnegative sparse code is normalized in RMS rather than simplex coordinates.
            same_query=aq
            if 'predictive' in diag:
                same_query=aq*(q.sum(-1,keepdim=True)/aq.sum(-1,keepdim=True).clamp_min(1.e-20))
                torch.testing.assert_close(same_query.sum(-1),q.sum(-1),rtol=1.e-5,atol=1.e-5)
                aqflat=q.mean(-1,keepdim=True).expand_as(q)
            record(same_total=use(u,r,query=same_query),branch=use(u,r,skip=True),query=q,query_changed=aq)
        record(answer=rows[:,34],query_answer=alt[:,34],task=info[:,0],raw=guess,off=uned.argmax(-1),
               replay=use(u,r),alternate=other,read=use(u,altd['r'][:,t],other_gain,aq),
               write=use(u[idx^1],r,swap=True),uniform=use(u,uniform,flat_gain,aqflat),rotate=use(u,rolled,roll_gain,aqroll),
               read_values=r,read_changed=altd['r'][:,t],norm=u.norm(dim=-1))
        if 'write_by_expert' in diag:
            loc=torch.tensor([9,15,21,27],device=x.device)
            record(tool_per_expert=diag['write_by_expert'][:,loc])
            for intervention in ('sharewrite','swapwrite'):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    cf=m.predict(x,disable=(intervention,))
                record(**{intervention:prob(cf).argmax(-1)})
        if 'weight' in diag:
            loc=torch.tensor([9,15,21,27],device=x.device)
            record(tool_weight=diag['weight'][:,loc].reshape(n,4),odd_row=info[:,2])
        elif diag['strength'] is not None:
            # strength row j-1 is applied when the model has just read token j.
            loc=torch.tensor([9,15,21,27],device=x.device)
            w=diag['strength']
            amp=w[:,loc-int(w.size(1)!=x.size(1))]
            if amp.ndim==3:amp=amp.mean(-1)
            record(tool_weight=amp,odd_row=info[:,2])
        if diag.get('D') is not None:
            record(sum_diff=(u-u[idx^1]).abs().mean(-1))
    d={k:torch.cat(v).cpu().numpy() for k,v in pieces.items()}
    out={}
    assert np.array_equal(d['raw'],d['replay'])
    for pred in ('raw','off','replay','uniform','rotate','alternate','read','write'):
        label=(d['query_answer'] if pred in ('alternate','read') else
               d['answer'][np.arange(len(data))^1] if pred=='write' else d['answer'])
        out[pred]=summarize(label,d[pred],d['task'])
    if 'branch' in d:out['branch']=summarize(d['answer'],d['branch'],d['task'])
    if 'same_total' in d:out['same_total']=summarize(d['query_answer'],d['same_total'],d['task'])
    if 'only_gain' in d:
        for k in ('only_gain','only_block','only_flat','only_active','only_amount'):
            if k not in d:continue
            out[k]=summarize(d['answer'] if k=='only_flat' else d['query_answer'],d[k],d['task'])
    if 'tool_per_expert' in d:
        for k in ('sharewrite','swapwrite'):
            out[k]=summarize(d['answer'],d[k],d['task'])
    if 'tool_weight' in d:
        sel=d['task']>0
        y=d['tool_weight'][sel]
        ix=d['odd_row'][sel]
        out.update(correct_write=float((y.argmax(1)==ix).mean()),
                   odd_amp=float(y[np.arange(len(ix)),ix].mean()),
                   typical_amp=float(y[np.arange(4)[None,:]!=ix[:,None]].mean()))
    for k in ('off','uniform','rotate','read','write'):
        out[k]['original']=summarize(d['answer'],d[k],d['task'])['odd']
    return d,out

def run(stage,split):
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    train=ROOT/stage
    verify(train)
    dst=ROOT/(stage+'_'+split+'_badge'+os.environ.get('BADGE_REPLAY',''))
    dst.mkdir()
    shutil.copy(HERE/'badge_audit.py',dst/'badge_audit.py')
    pack=None;seen={};details={};counts={};summary=[]
    for leaf in sorted(train.glob('s*/final.pt')):
        tag=leaf.parent.name
        cfg=json.load(open(leaf.parent/'config.json'))
        src=cfg['data'];folder=ROOT/src
        if pack is None:
            verify(folder)
            pack=datasets(src,split,'cuda')
            seen['source']=src
        assert seen['source']==src
        metrics=json.load(open(leaf.parent/'metrics.json'))
        assert metrics['budget']==metrics['checkpoint']['tokens']==metrics['tensorboard']['last_token']
        assert metrics['updates']>0
        common=tuple(metrics[k] for k in ('stream_sha256','trunk_sha256','budget','updates'))
        assert counts.setdefault(metrics['seed'],common)==common
        m=restore(leaf.parent)
        batch=cfg['batch']
        truth=evaluate(m,pack,batch,output=dst/(tag+'_pred.npz'))
        m.eval()
        npdata=np.load(dst/(tag+'_pred.npz'))
        d=summarize(npdata['answer'],npdata['pred'],npdata['task'])
        assert d['badge']==truth['forward']['pair'] and d['flag']==truth['reverse']['pair']
        if split=='dev':
            assert metrics['dev']['macro_pair']==truth['macro_pair']
            assert np.array_equal(np.load(leaf.parent/'dev.npz')['pred'],npdata['pred'])
        result=dict(tag=tag,arm=cfg['arch']['arm'],seed=cfg['seed'],params=metrics['params'],
                    targets=metrics['budget'],nll=truth['nll'],**d)
        if hasattr(m,'traces') and (hasattr(m,'study_u') or getattr(m,'head_arm',m.arm).startswith(('salient_','adaptive_','queries_','operator_','basis_','binding_','innov_','contrast_','combined_','cond_','fork_','onefn_','registers_','lean_','average_','nonlinear_','persist_'))):
            data,values=switches(m,pack,folder,batch)
            assert np.array_equal(data['raw'],npdata['pred'])
            np.savez(dst/(tag+'_factors.npz'),**data)
            details[tag]=values
            result.update({k:values[k]['odd'] for k in ['off','uniform','rotate','alternate','read','write']})
            result.update({k:values[k] for k in ['correct_write','odd_amp','typical_amp'] if k in values})
            result.update({k:values[k]['odd'] for k in ('sharewrite','swapwrite','only_gain','only_block','only_flat','only_active','only_amount','same_total','branch') if k in values})
        summary.append(result)
        print(tag,*[round(result[k],4) for k in ['regular','badge','flag','off','uniform','read','write'] if k in result],flush=True)
    save(dst/'details.json',details)
    dump(dst/'scores.csv',summary)
    seal(dst,dict(parent=sha(train/'manifest.json'),data=seen['source'],split=split,stage=stage))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])

