"""Conditional residual bank created *after* the common mapping has learned.

The branch learns solely from token loss. A separate sealed parent supplies
the shared computation for a second phase. The saved model is self-contained.
"""
import torch
from contrast_route import ContrastRoute, parse_contrast_arm
from delta_bank import DeltaBank
from select_updates import PHASES, activate, selection

_LEGACY_PHASES = ('locked', 'all', 'reset', 'simultaneous')
_SELECTIVE_PHASES = frozenset(PHASES)


def decode(name):
    if not isinstance(name, str):
        raise TypeError(name)
    parts = name.split('_', 8)
    if len(parts) != 9:
        raise ValueError(name)
    prefix, phase, kind, source, act, n, r, scale, parent = parts
    if prefix != 'delta' or not parent.startswith('contrast_'):
        raise ValueError(name)
    if phase in _LEGACY_PHASES:
        if scale not in ('25', '50', '100', '200'):
            raise ValueError(name)
        return phase, kind, source, act, int(n), int(r), int(scale) / 100., parent
    if phase in _SELECTIVE_PHASES:
        if (kind, source, act, n, r, scale) != ('factor', 'innovation', 'tanh', '248', '8', '100'):
            raise ValueError(name)
        _, _, _, gate, content, experts, dim_k, _ = parse_contrast_arm(parent)
        if gate != 'exp' or content not in ('event', 'err') or experts != 4 or dim_k != 128:
            raise ValueError(name)
        return phase, kind, source, act, 248, 8, 1.0, parent
    raise ValueError(name)


class ResidualBranch(ContrastRoute):
    def __init__(self, arm, **kw):
        phase, kind, source, act, n, r, scale, parent = decode(arm)
        super().__init__(parent, **kw)
        self.parent_arm = parent
        self.arm = arm
        self.phase = phase
        self.residual_scale = scale
        if phase in _SELECTIVE_PHASES:
            if self.operator_query != 'both' or self.salient_experts != 4 or self.salient_dim != 128:
                raise ValueError(arm)
            self.extension = None
            activate(self, phase)
        else:
            if phase == 'locked':
                self.requires_grad_(False)
            self.extension = None if phase == 'reset' else DeltaBank(
                self.vocab, self.salient_dim,
                features=n, rank=r, kind=kind, source=source, activation=act, topk=32,
            )

    def _run(self,x,disable,return_traces):
        off={disable} if isinstance(disable,str) else set(disable)
        public,old,info=super()._run(x,off,True)
        ext=self.extension
        if ext is None or 'nochild' in off or info['u'] is None:
            return (public,old,info) if return_traces else old
        change,code=ext(x,old[0],info['u'],return_codes=True)
        strength=info['r'][...,1:].sum(-1,keepdim=True)
        raw=self.residual_scale*2*strength*change
        increment=(raw.to(self.salient_u.dtype)@self.salient_u.T).float()
        pred=((old[0].float()+increment).log_softmax(-1),*old[1:])
        if return_traces:
            info.update(code=code,change=change,before=old[0])
            return public,pred,info
        return pred


def training_source(arm,data,seed,epochs):
    from util import ROOT,sha,json
    from parent_release import name
    phase,*_,parent=decode(arm)
    if phase=='simultaneous':return {}
    assert arm.startswith('delta_') and data.startswith('corpus_alias_')
    source_arm='risk_all_10_'+parent
    key=name(data,source_arm)
    d=ROOT/key
    manifest=json.load(open(d/'manifest.json'))
    record=json.load(open(d/'metrics.json'))
    assert manifest['files']['final.pt']==record['checkpoint']['sha256']==sha(d/'final.pt')
    assert manifest['files']['metrics.json']==sha(d/'metrics.json')
    assert record['seed']==seed and record['model']['arm']==source_arm
    assert record['budget']==record['checkpoint']['tokens']==65536*35
    assert record['updates']==1024 and epochs>=1
    return dict(parent_release=key,parent_digest=sha(d/'manifest.json'),
                parent_file=record['checkpoint']['sha256'],parent_tokens=record['budget'],
                parent_trunk=record['trunk_sha256'],parent_stream=record['stream_sha256'],
                parent_seconds=record['train_seconds'],phase=phase,skip_epochs=1)


def restore_parent(m,c):
    from util import ROOT,sha
    path=ROOT/c['parent_release']
    assert sha(path/'manifest.json')==c['parent_digest']
    assert sha(path/'final.pt')==c['parent_file']
    record=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    saved=record['config']
    assert record['tokens']==c['parent_tokens'] and saved['dataset_sha256']==c['dataset_sha256']
    assert saved['arch']['arm']=='risk_all_10_'+m.parent_arm and saved['seed']==c['seed']
    assert c['data_seed']==saved['data_seed'] and saved['epochs']==1
    old=record['model']
    assert set(old)=={k for k in m.state_dict() if not k.startswith('extension.')}
    status=m.load_state_dict(old,strict=False)
    assert not status.unexpected_keys and all(k.startswith('extension.') for k in status.missing_keys)
    if m.phase=='locked':
        assert all(p.requires_grad==k.startswith('extension.') for k,p in m.named_parameters())
    elif m.phase in _SELECTIVE_PHASES:
        assert m.extension is None and not status.missing_keys
        trainable=selection(m,m.phase)
        assert all(p.requires_grad==(k in trainable) for k,p in m.named_parameters())
        for k,v in old.items():
            assert torch.equal(m.state_dict()[k],v.to(m.state_dict()[k].device))

