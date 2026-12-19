"""Next-token storage layout keeps full scientific metrics and final checkpoints."""
from universal import *
import remote, matrix
import pytest

def test_staging(tmp_path,monkeypatch):
    base=tmp_path/'run';base.mkdir()
    monkeypatch.setenv("OUT",str(base))
    monkeypatch.setenv('EXPERIMENT_GPUS','4')
    monkeypatch.chdir(tmp_path)
    save(tmp_path/'dry.json',dict(compact=True,models=[1,2,3,4]))
    calls=[]
    def run(name,out,mode,g):
        assert g==4 and (out==base)==(mode=='train')
        if mode=='smoke':assert out.resolve().parent==Path('/tmp')
        calls.append('start '+mode)
        (out/mode).mkdir()
        (out/mode/'gpu0.log').write_text("unit")
    def check(spec,out,mode,g):
        assert spec['compact'] and calls[-1]=='start '+mode
        calls.append('audit '+mode)
        save(out/(mode+'_checked.json'),dict(ok=True))
        if mode=='smoke':save(out/'restart_checked.json',{'exact':True})
    monkeypatch.setattr(remote,'spawn',run)
    monkeypatch.setattr(remote,'verify',check)
    remote.launch('dry')
    assert calls==['start smoke','audit smoke','start train','audit train']
    assert not (base/'smoke').exists() and (base/'train').exists()
    assert read(base/'smoke_checked.json')['ok'] and read(base/'restart_checked.json')['exact']
    assert (base/'engineering/gpu0.log').read_text()=='unit'

def test_config_invariant(monkeypatch):
    stage=read(HERE/'recipes/n8e.json')
    old={k:v for k,v in stage.items() if k!='compact'}
    for m in stage['models']:
        for smoke in (True,False):
            c=matrix.config(stage,m,stage['worlds'][0],'base',smoke)
            assert c.pop('compact') is True
            assert c==matrix.config(old,m,stage['worlds'][0],'base',smoke)
            assert c['task_config']['split']==('dev' if smoke else 'eval')

