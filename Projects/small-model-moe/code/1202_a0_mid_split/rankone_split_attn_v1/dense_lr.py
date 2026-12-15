"""Decoder-matrix LR control with the original AdamW checkpoint group layout."""
import math

import torch


FAMILIES = {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}


def decoder_matrix_names(model):
    return {name for name,_ in model.named_parameters() if name.startswith('layers.')
            and name.endswith('.weight') and name.rsplit('.',2)[-2] in FAMILIES}


def ramp_multiplier(step, cfg):
    target=float(cfg.get('multiplier',1.))
    if not math.isfinite(target) or target<=0 or (target<1 and not cfg.get('allow_below_one',False)):
        raise ValueError('decoder LR multiplier must be finite and >=1')
    fraction=min(1.,max(0.,(step-int(cfg.get('start_step',0))+1)/max(1,int(cfg.get('ramp_steps',64)))))
    return 1.+(target-1.)*fraction


class DecoderMatrixAdamW(torch.optim.AdamW):
    def __init__(self, params, *, model, **kwargs):
        super().__init__(params,**kwargs)
        self.target_names=decoder_matrix_names(model)
        self.target_ids={id(p) for n,p in model.named_parameters() if n in self.target_names}
        self.matrix_lr_multiplier=1.
        self.lr_contract=None

    def step(self, closure=None):
        c=float(self.matrix_lr_multiplier)
        if not math.isfinite(c) or c<=0:
            raise ValueError('invalid decoder LR multiplier')
        if c==1.:
            return super().step(closure)
        original=self.param_groups
        temporary=[]
        for group in original:
            for selected in [True,False]:
                params=[p for p in group['params'] if (id(p) in self.target_ids)==selected]
                if params:
                    g={**group,'params':params}
                    if selected:
                        g['lr']=group['lr']*c
                        g['weight_decay']=group['weight_decay']/c
                    temporary.append(g)
        self.param_groups=temporary
        try:
            return super().step(closure)
        finally:
            # State remains keyed by the same Parameters. Save the original two
            # groups so both original-baseline and same-policy resumes are compatible.
            self.param_groups=original

    def state_dict(self):
        result=super().state_dict()
        result['decoder_matrix_lr_state']=dict(version=1,target_names=sorted(self.target_names),
                                               multiplier=self.matrix_lr_multiplier)
        result['group_lr_contract']=self.lr_contract
        return result

    def load_state_dict(self, state_dict):
        state=dict(state_dict)
        if state.pop('group_lr_contract',None)!=self.lr_contract:raise ValueError('dense LR contract changed on resume')
        policy=state.pop('decoder_matrix_lr_state',None)
        if policy:
            if policy['version']!=1 or set(policy['target_names'])!=self.target_names:
                raise ValueError('decoder matrix LR checkpoint scope mismatch')
            self.matrix_lr_multiplier=float(policy['multiplier'])
        return super().load_state_dict(state)
