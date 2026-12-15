"""Independent R/UV/B rates and checkpointable paired suffix data-order seeds."""
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from data import BinaryTokenCorpus


def multiplier(step,cfg,allow_zero=False):
    target=float(cfg.get('multiplier',1.))
    if not math.isfinite(target) or target<0 or (not allow_zero and target==0):raise ValueError('invalid independent group LR multiplier')
    fraction=min(1.,max(0.,(step-int(cfg['start_step'])+1)/max(1,int(cfg.get('ramp_steps',64)))))
    return 1+(target-1)*fraction


class PairedSuffixCorpus(BinaryTokenCorpus):
    def __init__(self,manifest,seq_len,vocab,settings,micro,accumulation,world):
        super().__init__(manifest,seq_len,vocab);self.settings=dict(settings);self.samples_per_step=micro*accumulation*world
        self.start=int(settings['start_step'])*self.samples_per_step;self.stop=int(settings['end_step'])*self.samples_per_step
        path=Path(settings['permutation']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=settings['sha256']:raise ValueError('suffix permutation hash changed')
        self.permutation=np.load(path,mmap_mode='r');assert self.permutation.shape==(self.stop-self.start,)
        self.sampler_contract={**settings,'samples_per_step':self.samples_per_step,'sequence_length':seq_len}

    def batch(self,split,step,micro_step,rank,batch_size,world_size,accumulation,device):
        if split!='train':return super().batch(split,step,micro_step,rank,batch_size,world_size,accumulation,device)
        first=((step*accumulation+micro_step)*world_size+rank)*batch_size
        if first<self.start or first+batch_size>self.stop:raise RuntimeError('outside locked suffix permutation')
        indices=self.start+self.permutation[first-self.start:first-self.start+batch_size]
        samples=np.empty((batch_size,self.seq_len+1),dtype=np.int64)
        for row,index in enumerate(indices):
            shard=int(np.searchsorted(self.ends['train'],index,side='right'));prior=0 if not shard else int(self.ends['train'][shard-1])
            offset=(int(index)-prior)*self.seq_len;samples[row]=self._array('train',shard)[offset:offset+self.seq_len+1]
        tokens=torch.from_numpy(samples)
        return tokens[:,:-1].to(device,non_blocking=True),tokens[:,1:].to(device,non_blocking=True)
