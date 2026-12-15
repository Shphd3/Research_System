"""Actual Dense reference topology on four physical ranks, with exact masks."""
import hashlib
import numpy as np
import torch
from dense_sae.data import ReferenceTopologyBlockSampler
from moe_baseline.token_policy import mask_update_targets

class DenseReferenceStream:
    def __init__(self,dataset,cfg,rank,progress=0,epoch=0):
        self.dataset,self.cfg,self.rank=dataset,cfg,rank
        self.progress,self.epoch=progress,epoch
        assert cfg['reference_world_size']==4 and cfg['reference_sequences_per_lane_per_update']==32
        self.reset()

    def reset(self):
        self.sampler=ReferenceTopologyBlockSampler(self.dataset,num_replicas=4,rank=self.rank,
            seed=self.cfg['seed'],reference_replicas=4,reference_rank_block_size=512,
            reference_samples_per_update=32,samples_per_update=32,shuffle=False)
        self.steps_per_epoch=len(self.sampler)//32
        assert len(self.sampler)%32==0
        self.sampler.set_epoch(self.epoch);self.sampler.set_start_offset(self.progress*32)
        self.iterator=iter(self.sampler)

    def next_ids(self):
        if self.progress==self.steps_per_epoch:
            self.progress=0;self.epoch+=1;self.reset()
        return [next(self.iterator) for _ in range(32)]

    def batches(self,micro,global_token_limit=262144):
        ids=self.next_ids();self.progress+=1
        assert len(ids)==32 and 32%micro==0
        batches=[]
        for start in range(0,32,micro):
            pairs=[self.dataset[i] for i in ids[start:start+micro]]
            batches.append((torch.stack([p[0] for p in pairs]),torch.stack([p[1] for p in pairs])))
        return mask_update_targets(batches,global_token_limit,self.rank,4),ids

    def state(self):
        value=dict(epoch=self.epoch,updates_in_epoch=self.progress,reference_rank=self.rank,
            reference_world_size=4,sequences_per_reference_update=32,shuffle=False,
            sampler_seed=self.cfg['seed'],reference_sample_offset=self.progress*32,
            sampler='Dense ReferenceTopologyBlockSampler; full reference superblocks')
        if self.progress<self.steps_per_epoch:
            self.sampler.set_start_offset(self.progress*32);iterator=iter(self.sampler)
            value['next_sample_ids']=[next(iterator) for _ in range(32)]
        else:value['next_sample_ids']=None
        return value


def global_fingerprint(all_ids,all_mask):
    indices=np.asarray(all_ids,dtype=np.int64).reshape(-1)
    masks=np.asarray(all_mask,dtype=np.bool_).reshape(len(indices),2048)
    order=np.argsort(indices)
    indices=np.ascontiguousarray(indices[order]);masks=np.ascontiguousarray(masks[order])
    h=hashlib.sha256();h.update(indices.tobytes());h.update(masks.tobytes())
    return h.hexdigest(),int(indices.min()),int(indices.max()),int(masks.sum())
