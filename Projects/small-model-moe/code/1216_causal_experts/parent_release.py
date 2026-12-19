"""Snapshot a verified, finished arm without sealing an active development sweep."""
from util import *
from real_results import verify
from registry import register
import sys


def name(data,arm):
    short=hashlib.sha256(arm.encode()).hexdigest()[:12]
    return f'parent_{data.removeprefix("corpus_alias_")}_{short}'


def export(stage,j,world,cond):
    tag=f'{stage}_{cond}{world}'
    data=f'corpus_alias_{cond}{world}'
    dataset=ROOT/data
    verify(dataset)
    group=ROOT/tag
    settings=group/(stage+'.json')
    assert sha(settings)==sha(HERE/'recipes'/(stage+'.json'))
    arm=sum(json.load(open(settings))['queues'],[])[j]
    source=group/f's{world+2000}_{arm}'
    s=json.load(open(source/'metrics.json'))
    c=json.load(open(source/'config.json'))
    assert s['checkpoint']['tokens']==s['budget']==s['tensorboard']['last_token']==65536*35
    assert s['model']['arm']==arm and c['seed']==world+2000
    assert c['dataset_sha256']==sha(dataset/'manifest.json')
    assert c['epochs']==1 and c['rows']==65536 and c['batch']==64
    assert s['checkpoint']['sha256']==sha(source/'final.pt')
    key=name(data,arm);dest=ROOT/key
    if not dest.exists():
        dest.mkdir()
        for f in ('final.pt','dev.npz','config.json','curve.jsonl','metrics.json'):
            shutil.copy2(source/f,dest/f)
        save(dest/'source.json',dict(parent=tag,location=str(source),data=data,
             code_sha=sha(group/'src/code.sha256'),arm=arm,config_sha=sha(settings)))
        shutil.copy2(__file__,dest)
    register(key)
    assert json.load(open(dest/'source.json'))['location']==str(source)
    assert sha(dest/'final.pt')==s['checkpoint']['sha256']
    print(key,s['stream_sha256'],flush=True)


if __name__=='__main__':
    for w in map(int,sys.argv[4:]):export(sys.argv[1],int(sys.argv[2]),w,sys.argv[3])

