"""Introduce a second learned readout only after an initial fraction of the training stream.

The fraction is measured in consumed prediction targets; neither the dataset name
nor a class of questions determines it. Both branch computations are always
executed to keep arithmetic, allocations and the optimizer schedule comparable.
"""
import math
import torch
from parallel_memory import ParallelMemory


class StagedMemory(ParallelMemory):
    def __init__(self,arm,**kw):
        name,first,hold,ramp,parent=arm.split('_',4)
        if name!='staged' or first not in ('event','context','neither','both','wash'):
            raise ValueError(arm)
        if hold not in ('0','10','25','50','75') or ramp not in ('0','10','25'):
            raise ValueError(arm)
        if int(hold)+int(ramp)>100 or not parent.startswith('parallelmem_add_'):
            raise ValueError(arm)
        super().__init__(parent,**kw)
        self.arm,self.parent_arm=arm,parent
        self.first,self.hold,self.ramp=first,int(hold)/100.,int(ramp)/100.
        # For an unscheduled forward/graph audit use the deployed graph.
        # Train, preemption recovery and the smoke replay set the fraction before each update.
        self.register_buffer('introduced',torch.ones((),dtype=torch.float32))

    @torch.no_grad()
    def set_read_progress(self,fraction):
        progress=float(fraction)
        if not 0.<=progress<=1. or not math.isfinite(progress):raise ValueError(progress)
        if progress>=1. or self.first=='both':tau=1.
        elif progress<=self.hold:tau=0.
        elif self.ramp==0.:tau=1.
        else:tau=min(1.,(progress-self.hold)/self.ramp)
        self.introduced.fill_(tau)

    def revise(self,z,state,r):
        prefix,a,b=state.split((self.salient_dim*2,1,1),dim=-1)
        tau=self.introduced
        if self.first in ('context','neither'):a=a*tau
        if self.first in ('event','neither'):b=b*tau
        if self.first=='wash':b=b*(1.-tau)
        return super().revise(z,torch.cat([prefix,a,b],-1),r)

