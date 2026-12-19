"""Full-capacity non-routed controls with the same residual writer as Innovation."""
import torch
from torch import nn
from operator_controls import SharedOperator
from innovation import Innovation,parse_innovation

class OneFunction(SharedOperator):
    innovation=Innovation.innovation
    def __init__(self,arm,**kw):
        prefix,fn,sub=arm.split('_',2)
        if prefix!='onefn' or fn not in ('average','nonlinear'):raise ValueError(arm)
        gate,content,initial,e,k,base=parse_innovation('innov_'+sub)
        super().__init__(f'{fn}_gated_both_unit_{e}_{k}_{base}',**kw)
        self.arm=arm
        self.innovation_gate=gate
        self.innovation_content=content
        with torch.no_grad():self.query_write_a.fill_(initial)
        if content=='free':self.expect=nn.Parameter(torch.ones(()))

