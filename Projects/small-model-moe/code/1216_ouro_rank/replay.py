"""Native decoder, no early exit. Cache only the unperturbed prefix of each condition."""
import sys
# The project environment contains optional binaries built for other versions of torch.
for name in ('flash_attn','torchvision','librosa','torchaudio'):
    sys.modules[name]=None
import torch
import torch.nn.functional as F
from ouro.modeling_ouro import OuroForCausalLM
from ouro.configuration_ouro import OuroConfig
from inputs import MODEL, sha, WEIGHT_SHA

def load_model():
    assert sha(MODEL/'model.safetensors')==WEIGHT_SHA
    net,info=OuroForCausalLM.from_pretrained(str(MODEL),local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
    assert not any(info.values()),info
    cfg=net.config
    assert (cfg.total_ut_steps,cfg.num_hidden_layers,cfg.hidden_size,cfg.num_key_value_heads,
            cfg.head_dim,cfg.vocab_size)==(4,24,2048,16,128,49152)
    assert cfg._attn_implementation=='sdpa'
    return net.eval().requires_grad_(False).cuda()

def projection(net,j,b):
    return getattr(net.model.layers[j].self_attn,b.lower()+'_proj')

def loss(logits,y):
    ce=F.cross_entropy(logits.flatten(0,1).float(),y.flatten(),reduction='none')
    return ce.view_as(y).double().mean(1)

class Prefix(list):
    pass

def native(net,X,observe=False,edits=None):
    """One HF call. Count hooks independently by physical layer and by block."""
    residuals, kv, calls, handles=Prefix(),{}, {}, []
    def capture(i):
        def before(module,args,kw):
            assert len(residuals)==kw['current_ut']*24+i
            assert kw['past_key_value'] is None
            if not residuals:
                residuals.kwargs={k:kw[k] for k in ('attention_mask','position_ids','cache_position','position_embeddings','use_cache')}
            else:
                assert kw['attention_mask'] is residuals.kwargs['attention_mask']
            residuals.append(args[0])
        return before
    def callback(i,b):
        def hook(module,args,out):
            loop=calls.get((i,b),0)
            calls[i,b]=loop+1
            if observe and b in ('K','V'):
                kv[loop,i,b]=out
            if edits and (loop,i,b) in edits:
                return F.linear(args[0],edits[loop,i,b])
        return hook
    for i,layer in enumerate(net.model.layers):
        handles.append(layer.register_forward_pre_hook(capture(i),with_kwargs=True))
        for b in 'QKVO':
            handles.append(projection(net,i,b).register_forward_hook(callback(i,b)))
    try:
        logits=net(input_ids=X[:,:-1].contiguous(),use_cache=False,exit_at_step=3,
                   use_weighted_exit=False).logits
        assert len(residuals)==96 and len(calls)==96 and set(calls.values())=={4}
        return loss(logits,X[:,1:]),residuals,kv
    finally:
        for handle in handles:handle.remove()

class Suffix:
    """Capture 24 native decoder calls with the same fixed sequence length.

    Model weights stay at the same addresses. A temporary copy is restored on
    the same CUDA stream before the next call, even when layers are shared.
    """
    def __init__(self,net,reference):
        self.net=net
        h=self.h=torch.empty_like(reference[0])
        self.graphs=[]
        self.kwargs=reference.kwargs
        self.orig={(j,b):projection(net,j,b).weight.clone() for j in range(24) for b in 'QKVO'}
        def apply(j):
            v=net.model.layers[j](h,**self.kwargs)
            if j==23:v=net.model.norm(v)
            h.copy_(v)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            h.copy_(reference[0])
            for j in range(24):apply(j)
        torch.cuda.current_stream().wait_stream(stream)
        for j in range(24):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                apply(j)
            self.graphs.append(g)

    def run(self,cache,y,start,edits):
        self.h.copy_(cache[start])
        for n in range(start,96):
            j=n%24
            if n not in edits:
                self.graphs[j].replay()
                continue
            b,weight=edits[n]
            w=projection(self.net,j,b).weight
            try:
                w.copy_(weight)
                self.graphs[j].replay()
            finally:
                w.copy_(self.orig[j,b])
        return loss(self.net.lm_head(self.h),y)

    def verify(self,X,cache,base,edit_sets):
        checks={}
        for start in (0,23,24,59,95):
            actual=self.run(cache,X[:,1:],start,{})
            checks[str(start+1)]=(actual-base).abs().max().item()
        for name,edits in edit_sets.items():
            gold=native(self.net,X,edits={(n//24,n%24,b):w for n,(b,w) in edits.items()})[0]
            actual=self.run(cache,X[:,1:],min(edits),edits)
            checks[name]=(actual-gold).abs().max().item()
            assert not torch.equal(gold,base),name
        print('max sequence NLL errors',checks,flush=True)
        assert max(checks.values())==0
        return checks
