"""Standard four-expert, Top-2 controls matched on parameter and active training MAC.

Only the feed-forward widths change. We hash all initial overlapping weight
slices separately and still require full hashes to match within each layout.
"""
import hashlib
import torch
from torch import nn
from compensate import backbone, widen_shared


# (vocabulary, width, depth) -> extra width in dense blocks, combined width
# of the two selected experts. Individual expert width is one half of this.
LAYOUT = {(8192,256,4):(1792,224), (16384,512,6):(1216,1088)}


def bounds(m):
    return LAYOUT.get((m.vocab,m.dim,m.layers))


def trim(t,axis,n):
    a=t.shape[axis]
    assert n>0 and a>=n and a%2==n%2==0
    if a==n:return t
    pieces=[t[(slice(None),)*axis+(slice(s,s+n//2),)] for s in (0,a//2)]
    if torch.is_tensor(t):return torch.cat(pieces,dim=axis)
    import numpy as np
    return np.concatenate(pieces,axis=axis)


@torch.no_grad()
def set_widths(m, *, g176=False):
    if not bounds(m) or getattr(m,'fair_style',None)!='top' or getattr(m,'parts',None)!=0:
        raise ValueError('pairedwidth requires a standard Top-2 and a registered geometry')
    extra,n=bounds(m)
    if g176:
        if (m.vocab,m.dim,m.layers)!=(8192,256,4):
            raise ValueError('pairedwidth176 targets the 256-wide English model')
        # Keep the selected width at 224 for exact overlap with the previous controls.
        extra=2032
    if len(m.intra_layers)*2!=m.layers or m.intra_layers!=tuple(range(1,m.layers,2)):
        raise ValueError('unexpected layer layout')
    widen_shared(m,extra)
    for j,k in enumerate(m.intra_layers):
        for f in (m.blocks[k].ffn,m.intra_extra_ffns[j]):
            if f.hidden_dim<=n:raise ValueError(f.hidden_dim)
            for label in ('w_gate','w_up','w_down'):
                p=getattr(f,label)
                axis=int(label=='w_down')
                assert p.weight.shape[axis]==f.hidden_dim
                p.weight=nn.Parameter(trim(p.weight,axis,n).contiguous())
                p.out_features,p.in_features=p.weight.shape
            f.hidden_dim=n
    m.paired_layout=True


def _key(entries):
    h=hashlib.sha256()
    for name,t in entries:
        if torch.is_tensor(t):t=t.detach().cpu().numpy()
        h.update(name.encode());h.update(str(t.shape).encode());h.update(t.tobytes())
    return h.hexdigest()


def joint_hashes(m):
    if not bounds(m):return {}
    extra,n=bounds(m)
    def core():
        for name,t in backbone(m):
            p=name.split('.')
            if p[0]=='blocks' and int(p[1])%2==1 and p[2]=='ffn':
                assert p[3] in ('w_gate','w_up','w_down')
                t=trim(t,int(p[3]=='w_down'),n)
            yield name,t
    def additional():
        for name,t in m.state_dict().items():
            if name.startswith('intra_extra_ffns.'):
                label=name.split('.')[2]
                assert label in ('w_gate','w_up','w_down')
                yield name,trim(t,int(label=='w_down'),n)
    values=dict(ordinary_sha256=_key(core()),parallel_width=n,
        reallocated=bool(getattr(m,'paired_layout',False)))
    if hasattr(m,'intra_extra_ffns'):
        values['additional_sha256']=_key(additional())
    return values


def is_control(arm):
    return arm.endswith(('_pairedwidth','_pairedwidth176'))


def original_hashes(rows):
    """Group full initial hashes by layout and check every overlapping slice."""
    orig=[r for r in rows if not is_control(r['model']['arm'])]
    alt=[r for r in rows if is_control(r['model']['arm'])]
    assert orig
    assert len({r['trunk_sha256'] for r in orig})==1
    if alt:
        assert len({r['trunk_sha256'] for r in alt})==1
        assert len({r['widened_trunk_sha256'] for r in alt})==1
        for k in ('ordinary_sha256','parallel_width'):
            assert len({r['width_check'][k] for r in rows})==1,k
        aligned=[r for r in rows if 'expert_sha256' in r and 'aligned_' in r['model']['arm']]
        assert len(aligned)>len(alt)
        assert len({r['width_check']['additional_sha256'] for r in aligned})==1
        for r in rows:
            assert r['width_check']['reallocated']==is_control(r['model']['arm'])
        for group in (orig,alt):
            assert len({r['expert_sha256'] for r in group if 'aligned_' in r['model']['arm']
                        and 'expert_sha256' in r})==1
    return orig[0]['trunk_sha256']

