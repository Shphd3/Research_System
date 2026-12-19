import csv,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.record_writer import RecordWriter
from telemetry import check_events,save_state,write_json,store_rng


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def table(path,rows):
    with open(path,'w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def events(path,trace,verify=False):
    d=path/'tensorboard'
    d.mkdir()
    t=time.time()
    steps=len(trace)
    ticks=0
    with open(d/('events.out.tfevents.%d.acq'%int(t)),'wb') as f:
        writer=RecordWriter(f)
        writer.write(Event(wall_time=t,file_version='brain.Event:2').SerializeToString())
        def emit(step,values):
            obj=Summary(value=[Summary.Value(tag=k,simple_value=float(v)) for k,v in values.items()])
            writer.write(Event(step=step,wall_time=t,summary=obj).SerializeToString())
        for j,(inc,lr,loss,*extra) in enumerate(trace,1):
            ticks+=int(inc)
            assert np.isfinite(loss)
            emit(ticks,{'tokens/train_lm_loss':loss,'tokens/train_total_loss':loss,
                        'progress/optimizer_step':j})
            emit(j,{'updates/train_lm_loss':loss,'updates/learning_rate':lr,
                    'progress/tokens_seen':ticks,'progress/effective_tokens_per_update':inc,
                    **(extra[0] if extra else {})})
    if verify:
        assert check_events(path,steps,ticks)['count']==steps


def persist(p,paths,epoch,steps,tokens,meta,final=False):
    tensors={k:v.detach().cpu() for k,v in p.items()}
    assert all(torch.isfinite(t).all() for t in tensors.values())
    rng=store_rng('cuda' if next(iter(p.values())).is_cuda else 'cpu')
    for i,(path,settings) in enumerate(zip(paths,meta)):
        state=dict(model={k:v[i].clone() for k,v in tensors.items()},epoch=epoch,
                   tokens=tokens,step=steps,rng=rng,optimizer='SGD',momentum=0.,
                   weight_decay=0.,opt_state={},heads=1,stream_offset=epoch,**settings)
        save_state(path/('final.pt' if final else 'state_%03d.pt'%epoch),state)


def recover(paths,epoch,device):
    states=[torch.load(p/('state_%03d.pt'%epoch),map_location='cpu',weights_only=True) for p in paths]
    assert all(s['epoch']==epoch and s['stream_offset']==epoch and not s['opt_state'] for s in states)
    from telemetry import load_rng
    load_rng(states[0]['rng'])
    return {k:torch.stack([s['model'][k] for s in states]).to(device) for k in states[0]['model']}


def waiting(hits,consecutive=3):
    streak=0
    for j,hit in enumerate(hits,1):
        streak=streak+1 if hit else 0
        if streak==consecutive:
            return j
    return len(hits)+1
