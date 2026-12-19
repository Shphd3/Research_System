"""Separate read decisions per output channel block without increasing router width."""
import torch
from associative import Associative
from channel_read import channel_queries,channel_values


class ChannelMemory(Associative):
    def __init__(self, arm, **kwargs):
        # channel_<read mode>_<blocks>_<scale x100>_<active or 0>_assoc_...
        prefix,mode,g,a,k,base=arm.split('_',5)
        if prefix!='channel' or mode not in ('joint','mean','position','base','local'):
            raise ValueError(arm)
        if not all(t.isdigit() and str(int(t))==t for t in [g,a,k]):
            raise ValueError(arm)
        super().__init__(base,**kwargs)
        G=int(g)
        active=int(k)
        if (G<2 or self.assoc_dim%G or self.dim%G or active>G or
                (active and mode in ('base','local')) or not 0<=int(a)<=400):
            raise ValueError(arm)
        self.channel_groups=G
        self.channel_alpha=int(a)/100.
        self.channel_active=active
        self.channel_mode=mode
        self.arm=arm

    def split_heads(self,h,disabled):
        Q=self.assoc_qnet
        q,p,used=channel_queries(h,Q.weight,Q.bias,self.channel_groups,
                                self.channel_mode,self.channel_alpha,self.channel_active)
        if 'globalread' in disabled:q=p.unsqueeze(-2).expand_as(q)
        if 'averageread' in disabled:q=q.mean(-2,keepdim=True).expand_as(q)
        if 'rollchannels' in disabled:q=q.roll(1,-2)
        return q,p,used

    def revise(self,u,r,queries,values):
        mixed=channel_values(queries,values)
        if u.shape!=mixed.shape or r.shape!=(*mixed.shape[:-1],1):
            raise ValueError('Unexpected latent or gate size')
        return r.float()*(u.float()+self.assoc_beta.float()*mixed)

