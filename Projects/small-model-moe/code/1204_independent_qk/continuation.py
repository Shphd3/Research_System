"""Offline DDP checkpoint resharding; model/optimizer/extraction state is unchanged."""
import copy,hashlib,json
import numpy as np
import torch


def contract(cfg):
    value={k:cfg[k] for k in ['model','optimizer','training','distributed','rankone','data','spectral_normalization']}
    value['evaluation']=cfg['evaluation']
    value['run']={k:cfg['run'][k] for k in ['seed','dtype','initial_state']}
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def state_hash(obj):
    digest=hashlib.sha256()
    def visit(x):
        digest.update(type(x).__name__.encode())
        if torch.is_tensor(x):
            t=x.detach().cpu().contiguous();digest.update(str(t.dtype).encode());digest.update(str(tuple(t.shape)).encode())
            digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,np.ndarray):digest.update(str(x.dtype).encode());digest.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=repr):visit(k);visit(x[k])
        elif isinstance(x,(list,tuple)):
            for y in x:visit(y)
        else:digest.update(repr(x).encode())
    visit(obj);return digest.hexdigest()


def nominal(cfg):
    c=copy.deepcopy(cfg)
    for k in ['micro_batch_size','grad_accum_steps']:c['training'].pop(k)
    c['distributed']={}
    c['evaluation']['sequences']=cfg['evaluation']['batches']*cfg['evaluation']['micro_batch_size']*cfg['distributed']['world_size']
    c['evaluation'].pop('batches');c['evaluation'].pop('steps',None)
    c['rankone'].pop('residual_lr',None)
    return {k:c[k] for k in ['model','optimizer','training','distributed','rankone','data','evaluation','spectral_normalization']} | {'seed':c['run']['seed'],'dtype':c['run']['dtype'],'initial_state':c['run']['initial_state']}


def reshard(payload,source_cfg,targets,source_path):
    old_world=int(payload['world_size']);new_world=int(targets[0]['distributed']['world_size'])
    assert old_world==source_cfg['distributed']['world_size'] and old_world==2*new_world
    assert len(payload['rng_states'])==old_world and not payload.get('fork_reset_optimizer',False)
    assert source_cfg['model'].get('attention_dropout',0)==0,'RNG remapping requires dropout-free model'
    assert payload.get('sampler_contract') is None,'sequential corpus only'
    assert payload['lr_scheduler']['completed_steps']==payload['step']
    assert payload['optimizer'] and payload['data_position']['completed_optimizer_steps']==payload['step']
    old_batch=old_world*source_cfg['training']['micro_batch_size']*source_cfg['training']['grad_accum_steps']
    assert payload['data_contract']['tokens_per_optimizer_step']==old_batch*source_cfg['model']['max_seq_len']
    assert payload['data_position']['next_global_sequence']==payload['step']*old_batch
    assert payload['data_position']['tokens_seen']==payload['step']*payload['data_contract']['tokens_per_optimizer_step']
    for cfg in targets:
        assert nominal(cfg)==nominal(source_cfg),'unapproved scientific configuration change'
        assert cfg['distributed']['world_size']==new_world
        assert new_world*cfg['training']['micro_batch_size']*cfg['training']['grad_accum_steps']==old_batch
        if cfg['rankone']['enabled']:
            r=cfg['rankone']['residual_lr']
            assert r['multiplier'] in [1.,1.5,2.] and r['start_step']==payload['step'] and r['ramp_steps']==64
    out=dict(payload)
    out['world_size']=new_world;out['data_contract']=dict(payload['data_contract'])
    out['data_contract'].update(world_size=new_world,micro_batch_size=targets[0]['training']['micro_batch_size'],grad_accum_steps=targets[0]['training']['grad_accum_steps'])
    mapping=[r*2 for r in range(new_world)]
    out['rng_states']=[payload['rng_states'][r] for r in mapping]
    retained={k:state_hash(payload.get(k)) for k in ['model','optimizer','scheduler','rankone_ranks','rankone_blocks','extraction_events','lr_scheduler','data_position']}
    out['continuation_metadata']=dict(parent_checkpoint=str(source_path),parent_world_size=old_world,
        world_size=new_world,rng_source_ranks=mapping,parent_rng_states=payload['rng_states'],
        allowed_contracts=[contract(c) for c in targets],unchanged_state_sha256=retained,
        dropout_free=True,bitwise_trajectory_across_layouts_claimed=False)
    return out


def validate(cfg,payload):
    meta=payload.get('continuation_metadata')
    if meta:
        assert contract(cfg) in meta['allowed_contracts'],'continuation configuration differs from sealed contract'
        assert payload['world_size']==cfg['distributed']['world_size']
    return meta
