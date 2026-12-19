"""Check MM counts in both mathematical and explicitly evaluated dense paths.
Reporting ideal cost for a dispatched Top-k never substitutes for actual latency.
"""
from matrix import *
from torch.utils._python_dispatch import TorchDispatchMode

class Count(TorchDispatchMode):
    # Adapted from 1216_causal_experts/work_budget.py. Count full dense SDPA
    # with the math backend. Separately account for masks in useful-MAC figures.
    def __init__(self):self.ops={}
    def __torch_dispatch__(self,fn,types,args=(),kwargs=None):
        y=fn(*args,**(kwargs or {}))
        k=str(fn).split('.')[1]
        if k in ('mm','addmm','bmm','baddbmm'):
            a,b=args[:2] if k in ('mm','bmm') else args[1:3]
            count=y.numel()*a.shape[-1]
        elif k in ('mv','addmv'):
            count=args[int(k=='addmv')].numel()
        elif k in ('convolution','convolution_backward'):
            if k=='convolution':count=y.numel()*args[1][0].numel()
            else:count=args[0].numel()*args[2][0].numel()*(int(args[-1][0])+int(args[-1][1]))
        elif any(word in k for word in ('attention','_gemm','matmul','_linear','conv2','einsum')):
            raise RuntimeError(('unexpected operator',k))
        else:return y
        self.ops[k]=self.ops.get(k,0)+count
        return y
    @property
    def total(self):return sum(self.ops.values())
def calculate(c):
    torch.manual_seed(c['seed'])
    m=build(c['arch'])
    if 'context_gain' in c:
        from attach_gain import install
        install(m,c)
    if 'refine' in c:
        from refine import attach
        attach(m,c)
    n=sum(p.numel() for p in m.parameters())
    a=c['arch']
    tokens=1 if c['task']=='lookup' or c.get('task_config',{}).get('last') else m.span
    x=torch.randint(0,m.vocab,(2,m.span))
    with torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False):
        with Count() as f:
            z=m(x,last=tokens==1,trace='teacher' in c)
            primary=f.total
            loss=z['logits'].square().mean()+c['lb']*z['aux']
            if 'teacher' in c:
                from teach import teach_loss
                y=x[:,-1] if tokens==1 else x
                loss=loss+c['teacher']['weight']*teach_loss(m,z,y,**c['teacher']['args'])
        with Count() as b:loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert set(m.groups())=={'qk','vo','experts','router','rest'}
    if c["arch"].get("engine")=="per_layer":
        t,d,h,e,l=m.span,m.dim,m.hidden,m.experts,m.depth
        assert tokens in (1,t) and m.topk==2 and "teacher" not in c
        lengths=[t]*l
        if hasattr(m,'resolution'):
            assert l==3 and t%m.resolution==0
            lengths[1]=t//m.resolution
        full=2*sum(k*k for k in lengths)*d
        useful=sum(k*(k+1) for k in lengths)*d
        if m.first_window:
            assert not hasattr(m,'resolution')
            useful-=(t-m.first_window)*(t-m.first_window+1)*d
        if getattr(m,'scales',None):
            # Project at full length. Only the two attention products of
            # the coarse heads are computed on complete blocks.
            short=t//m.scales['step']
            width=(d//m.heads)*m.scales['count']
            full-=2*width*(t*t-short*short)
            useful-=width*(t*(t+1)-short*(short+1))
        masked=2*sum(lengths)*(e-m.topk)*d*h
        # Two projections per FFN, all four attention projections, dense router.
        extra = 4*d*e if getattr(m,'relation',None) else 0
        expected=tokens*d*m.vocab+sum(lengths)*(4*d*d+d*e+2*d*e*h)+full+t*extra
        assert n==(2*m.vocab+(0 if m.rotary else t)+1)*d+l*(4*d*d+d*e+2*d*e*h+2*d)+extra
        assert primary==2*expected and b.total==2*primary,(primary,b.total,expected)
        active=(primary/2-masked-full+useful)/tokens
        return dict(label=c['label'],params=n,trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                    teach_forward=0.,forward_full=primary/(2*tokens),forward_selected=active,
                    dense_train=(f.total+b.total)/(2*tokens),selected_train=3*active,
                    active_expert_params=l*2*m.topk*d*h,attention_allowed=useful/tokens,attention_full=full/tokens,targets=tokens)
    d=m.dim;t=m.span;r=m.stride;w=min(m.window,t)
    use_unet=m.trunk=='unet'
    l=(t+m.phase+r-1)//r if use_unet else t
    # SDPA attends to T, L and T positions. Count score and value products.
    # All triangular pairs included in ideal figure. The last partial block is computed.
    local_attn=(m.front=='attention')
    full=2*((1+int(local_attn))*t*t+m.depth*l*l)*d
    causal=t*(t+1)//2
    window=w*t-w*(w-1)//2 if use_unet else causal
    useful=2*(causal+window*local_attn+m.depth*l*(l+1)//2)*d
    if getattr(m,'bias_blocks',None):
        full+=l*l*d
        useful+=l*(l+1)//2*d
    masked=(3 if hasattr(m,'channel_moe') else 2)*t*(m.experts-m.topk)*m.hidden*d
    if c['arch'].get('engine') in (None,'inside'):
        rdim=d if m.feature=='plain' else 4*d
        stem_cost=t*8*d*d if local_attn else (0 if m.front=='identity' else t*m.kernel*d)
        estimate=stem_cost+m.depth*l*8*d*d+t*4*d*d+full+t*(2*d*m.experts*m.hidden+rdim*m.experts)+tokens*d*m.vocab
        if rdim!=d:estimate+=t*d*rdim
        if use_unet:estimate+=l*r*d*m.heads
        estimate+=(int(m.qk!='base')+int(m.vo!='base'))*2*t*d*d
        assert estimate==f.total//2,(estimate,f.ops,estimate-f.total//2)
    within=(f.total+b.total)/2
    # When the complete MoE result is detached, backward visits the
    # auxiliary pre-correction prediction but not this main expert bank.
    expert_factor=1 if getattr(m,'flow',None) in ('parallel','relative') else 3
    return dict(label=c['label'],params=n,trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                teach_forward=(f.total-primary)/(2*tokens),forward_full=primary/(2*tokens),forward_selected=(primary/2-masked-full+useful)/tokens,
                dense_train=within/tokens,selected_train=(within-3*(full-useful)-expert_factor*masked)/tokens,
                active_expert_params=sum(p.numel() for p in m.groups()['experts'])*m.topk//m.experts,
                attention_allowed=useful/tokens,attention_full=full/tokens,targets=tokens)
def run_counts(p,dest=None):
    torch.set_num_threads(1)
    rows=[calculate(c) for label,c in jobs(read(p),True)]
    if dest:
        with open(dest,'w') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in rows:print(r['label'],r['params'],r['forward_selected'],r['selected_train'],r['dense_train'])
if __name__=='__main__':run_counts(*sys.argv[1:])
