"""Shared execution and lineage helpers. No global state from a historical run."""
import os,sys,hashlib,json,csv,random,math,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
for path in ('1215_common_guided_selection','1205_looped_layer_exp1','1215_attention_update_allocation','1215_tail_acquisition'):
    sys.path.append(str(D.parent/path))
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","python")
import numpy as np
import torch
from torch.nn import functional as F
from telemetry import write_json as write,save_state
ROOT=Path('/data/250010109/MoE_Router/experiments/1216_condition_loop')
REPO=Path('/data/250010109/Research_System')
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def jload(path):
    return json.loads(Path(path).read_text())
def csvfile(file,rows):
    rows=list(rows)
    with Path(file).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def rseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
def setup():
    device=os.getenv("DEVICE","cuda")
    if device=='cuda':
        torch.cuda.set_device(int(os.environ['GPU_ID']))
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    else: assert device=='cpu'
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    print('ENV',sys.version,torch.__version__,np.__version__,device,torch.cuda.get_device_name() if device=='cuda' else 'engineering',flush=True)
    return device
def submit_entry(record):
    from fcntl import flock, LOCK_EX
    catalog=REPO/'assets/catalog.json'
    with (ROOT/'registry'/'write.lock').open('a') as f:
        flock(f,LOCK_EX)
        txt=catalog.read_text()
        prior=json.loads(txt)['assets']
        same=[r for r in prior if r['id']==record['id']]
        if same:
            assert same==[record]
            return
        slot=txt.index('[',txt.index('"assets"'))+1
        nxt=txt[:slot]+'\n    '+json.dumps(record,ensure_ascii=False,separators=(',',':'))+','+txt[slot:]
        assert json.loads(nxt)['assets'][1:]==prior
        assert catalog.read_text()==txt
        with catalog.open('r+') as fp:
            fp.write(nxt)
            fp.truncate()
def register_input(src,key,description):
    paths=sorted(p for p in src.rglob('*') if p.is_file() and p !=src/'manifest.json')
    manifest=src/'manifest.json'
    marks={str(p.relative_to(src)):sha(p) for p in paths}
    if manifest.exists(): assert jload(manifest)==marks
    else: write(manifest,marks)
    submit_entry(dict(id=key,category='dataset',title_cn=description,kind='synthetic_next_word',payload_status='PREPARED_DATA_PRESENT',
        projects=['small-model-moe'],required_projects=[],storage_owner='MoE_Router',identity=dict(manifest=str(manifest),sha256=sha(manifest),generated_by='Projects/small-model-moe/code/1216_condition_loop/',description=description,files=len(paths)),
        locations=[dict(expected='directory',path=str(src),probes=[dict(expected='file',path=p) for p in ['manifest.json',*marks]])]))
    print('registered',key,len(paths),flush=True)
def checksum_folder(src):
    for k,v in jload(src/'manifest.json').items():
        assert sha(src/k)==v,k
def ckpt(file,model,opt,step,digest,other=None):
    state=dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,tokens=step*64,
        input_sha=digest,cursor=step*64,rng=torch.get_rng_state(),numpy=np.random.get_state(),
        python=random.getstate(),cuda=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
        schedule=other)
    save_state(file,state)
def restore(file,model,opt,digest):
    s=torch.load(file,map_location='cpu',weights_only=False)
    assert s['input_sha']==digest and s['step']*64==s['cursor']==s['tokens']
    model.load_state_dict(s['model'])
    opt.load_state_dict(s['optimizer'])
    torch.set_rng_state(s['rng'])
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    if s['cuda'] is not None:torch.cuda.set_rng_state(s['cuda'])
    return s['step']
