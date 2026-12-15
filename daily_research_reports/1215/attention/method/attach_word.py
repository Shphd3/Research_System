"""Install the measured wordCal O correction for one synchronized Qwen3 inference batch."""
from contextlib import contextmanager
import math
from pathlib import Path
import torch

if __package__:
    from .local_write import PrefixWrite
else:
    from local_write import PrefixWrite

SHAPES = {'W':(1024,2048), 'gate':(4,1024), 'A':(2048,8), 'B':(4,1024,8), 'M':(8,1024)}

@contextmanager
def use_wordcal(model, checkpoint, *, shared_gain=1., expert_gain=1.):
    """Accept one trusted N3 wordCal final.pt, not a base or another method's weights.
    Call only on a non-sharded, eval-mode, fp32 Qwen3-0.6B-Base.
    Batch rows must be unpadded, aligned, not reordered and never recycled.
    Release the previous KV cache and prefix state together at each batch boundary.
    """
    layer=model.model.layers[19]
    att=layer.self_attn
    original=att.o_proj
    if model.training or not isinstance(original,torch.nn.Linear) or original.bias is not None:
        raise ValueError('Expect an unmodified bias-free O projection in an eval model')
    if tuple(original.weight.shape)!=SHAPES["W"] or original.weight.dtype!=torch.float32:
        raise ValueError('Requires the Qwen3-0.6B-Base FP32 projection at L19')
    if not all(math.isfinite(v) and 0<=v<=1 for v in (shared_gain,expert_gain)):
        raise ValueError('The tested real-model gains range from 0 to 1 inclusive')
    ck=torch.load(Path(checkpoint),map_location='cpu',weights_only=True)
    if ck.get('arm')!='wordCal' or ck.get('step')!=256 or ck.get('tokens')!=131072:
        raise ValueError('Unknown endpoint')
    z=ck['state']
    if set(z)!=set(SHAPES) or any(tuple(z[k].shape)!=shape or z[k].dtype!=torch.float32
            or not torch.isfinite(z[k]).all() for k,shape in SHAPES.items()):
        raise ValueError('Invalid wordCal parameters')
    state={k:v.detach().to(original.weight.device) for k,v in z.items()}
    state['W']=shared_gain*state['W']
    state['B']=expert_gain*state['B']
    op=PrefixWrite(original.weight,state).eval()
    hook=layer.input_layernorm.register_forward_hook(op.capture)
    try:
        att.o_proj=op
        yield op
    finally:
        att.o_proj=original
        hook.remove()
        op.reset()
