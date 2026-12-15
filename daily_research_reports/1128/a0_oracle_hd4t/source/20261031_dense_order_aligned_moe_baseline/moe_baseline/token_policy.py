"""Dense-compatible exact token boundaries; no model/optimizer changes."""

def next_token_limit(tokens, target, milestones, global_batch):
    assert 0 <= tokens < target
    boundary=min([v for v in milestones if v>tokens]+[target])
    return min(global_batch,boundary-tokens)


def mask_update_targets(batches, limit, rank, world):
    """Dense's four reference-rank prefix, combining its two logical lanes."""
    capacity=sum(int((y!=-100).sum()) for _,y in batches)
    base,extra=divmod(limit,world)
    remaining=base+int(rank<extra)
    assert 0 <= remaining <= capacity
    result=[]
    for x,y in batches:
        y=y.clone()
        eligible=(y!=-100).flatten().nonzero(as_tuple=True)[0]
        take=min(remaining,len(eligible))
        y.view(-1)[eligible[take:]]=-100
        remaining-=take
        result.append((x,y))
    assert remaining==0
    return result


def validate_amendment(old,new):
    allowed={'stage_stop_steps','stage_stop_tokens','target_tokens','max_steps',
             'checkpoint_every_updates','checkpoint_every_seconds',
             'validation_every_updates','milestone_tokens','checkpoint_boundary_policy',
             'historical_missing_milestones','parent_run'}
    changed={k for k in set(old)|set(new) if old.get(k)!=new.get(k)}
    assert changed<=allowed,('unauthorized training-contract change',changed-allowed)
    assert new['target_tokens']==50000000000
    assert new['checkpoint_every_updates']==1000
    assert new['checkpoint_every_seconds'] is None
    assert new['global_valid_tokens_per_update']==262144
    assert new['model']==old['model']
    return sorted(changed)
