"""Small local training runs with immutable inputs, replay and event accounting."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import shutil
import time
import platform

import numpy as np
import scipy
import torch

from panels import ROOT, HERE, REPO, BASE, write_json, sha
sys.path.insert(0, str(HERE.parent/'1215_attention_update_allocation'))
from telemetry import Events, check_events, save_state


def digest(state):
    import hashlib
    h = hashlib.sha256()
    for key, val in sorted(state.items()):
        h.update(key.encode())
        h.update(val.detach().numpy().tobytes())
    return h.hexdigest()


def fit(folder, spec, seed, train_hash, create, loss_fn, valid, inspect, smoke, finalize=None):
    """The loss function returns the full mean target NLL and optional train-only statistics."""
    start = time.perf_counter()
    steps = 6 if smoke else spec['steps']
    lr = spec['lr']
    count = int(valid.sum())
    assert count == valid.size and count > 0

    def init():
        torch.manual_seed(seed)
        net = create()
        params = [p for p in net.parameters() if p.requires_grad]
        return net, torch.optim.Adam(params,lr=lr)

    def update(model,opt,t):
        opt.zero_grad(set_to_none=True)
        pred = loss_fn(model,t)
        nll,aux=pred if isinstance(pred,tuple) else (pred,pred.new_zeros(()))
        assert nll.shape == valid.shape and torch.isfinite(nll).all()
        weighted=aux*spec.get('balance',0.)
        loss = nll.mean()+weighted
        loss.backward()
        opt.step()
        return nll.mean().item(),aux.item(),weighted.item(),loss.item()

    def snapshot():
        return dict(model=model.state_dict(), optimizer=opt.state_dict(), config=spec, rng=torch.get_rng_state(),
                    seed=seed, step=t, tokens=t*count, input_sha256=train_hash)

    model, opt = init()
    init_hash = digest(model.state_dict())
    expert_init = digest({'delta':model.delta})
    history = {0:inspect(model)}
    aux_name='router_penalty' if spec.get('penalty') else 'usage'
    losses = []
    writer = Events(folder)
    try:
        for t in range(1,steps+1):
            value = update(model,opt,t)
            losses.append(value)
            raw,aux,weight,total=value
            writer.prev=count*t
            for axis,step in [('tokens',count*t),('updates',t)]:
                for tag,val in [('train_lm_loss',raw),('train_total_loss',total),
                                (f'loss_component/{aux_name}_raw',aux),(f'loss_component/{aux_name}_weighted',weight)]:
                    writer.tb.add_scalar(f'{axis}/{tag}',val,step)
            writer.tb.add_scalar('progress/optimizer_step',t,count*t)
            writer.tb.add_scalar('updates/learning_rate',lr,t)
            writer.tb.add_scalar('progress/tokens_seen',count*t,t)
            writer.tb.add_scalar('progress/effective_tokens_per_update',count,t)
            if t in (1,4,8,16,32,64,96,steps):
                history[t]=inspect(model)
            if smoke and t == 3:
                save_state(folder/'resume.pt',snapshot())
                writer.close()
                model,opt=init()
                rec=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
                model.load_state_dict(rec['model'])
                opt.load_state_dict(rec['optimizer'])
                torch.set_rng_state(rec['rng'])
                assert rec['step']==3 and rec['tokens']==3*count
                writer=Events(folder)
                writer.prev=rec['tokens']
        if finalize:
            finalize(model)
        save_state(folder/'final.pt', snapshot())
    finally:
        writer.close()
    event=check_events(folder,steps,count*steps)
    assert event['count']==steps
    if smoke or 'balance' in spec:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        e=EventAccumulator(str(folder/'tensorboard')).Reload()
        for tag in e.Tags()['scalars']:
            points=e.Scalars(tag)
            unit=count if tag.startswith('tokens/') or tag=='progress/optimizer_step' else 1
            assert [p.step for p in points]==[i*unit for i in range(1,steps+1)]
            if 'loss' in tag:
                key=tag.rsplit('/',1)[1]
                col=['train_lm_loss',f'{aux_name}_raw',f'{aux_name}_weighted','train_total_loss'].index(key)
                assert np.allclose([p.value for p in points],np.array(losses)[:,col],rtol=1e-6)
    if smoke:
        ref,op=init()
        assert [update(ref,op,i) for i in range(1,steps+1)]==losses
        if finalize:
            finalize(ref)
        assert digest(ref.state_dict())==digest(model.state_dict())
    return model.eval(),dict(first_loss=losses[0][0],last_loss=losses[-1][0],events=event,check=smoke,
                trace=history,initial=init_hash,expert_init=expert_init,
                params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                seed=seed,seconds=time.perf_counter()-start)


def launch(stage, keys, specs, worker, source='inputs', workers=5):
    root = ROOT/stage
    root.mkdir(exist_ok=False)
    folder = root/'source'
    folder.mkdir()
    log = REPO/'research/small-model-moe/main/explore/1216_learned_router/log.md'
    files = list(HERE.glob('*.py'))+[BASE/'stress_data.py',BASE/'task.py',
              HERE.parent/'1215_attention_update_allocation/telemetry.py',log]
    for f in files:
        shutil.copyfile(f,folder/f.name)
    data_hash=sha(ROOT/source/'manifest.json')
    meta=dict(keys=keys,config=specs,stage=stage,dataset='data_lr1216_'+source,
              dataset_hash=data_hash,hashes={p.name:sha(p) for p in folder.iterdir()},
              versions=dict(torch=str(torch.__version__),numpy=np.__version__,
                            python=platform.python_version(),scipy=scipy.__version__),
              start=time.time(),completed=False,device='cpu')
    write_json(root/'run.json',meta)
    tasks = [(stage,*key,specs) for key in keys]
    with ProcessPoolExecutor(max_workers=min(workers,len(keys))) as pool:
        rows = list(pool.map(worker,tasks))
    write_json(root/'results.json',rows)
    meta.update(completed=True,elapsed=time.time()-meta['start'],
                checkpoints=len(keys)*len(specs)*(2 if stage.startswith('smoke') else 1))
    write_json(root/'run.json',meta)
    print('completed',stage,len(rows),round(meta['elapsed'],2),flush=True)
