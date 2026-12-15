"""Inventory the five model families and verify durable state digests."""
from concurrent.futures import ThreadPoolExecutor
import argparse,json
from pathlib import Path
from inputs import BASE,ORACLE,NARROW,COS,HD,A0_R03,MILE,OLD,OUT,digest

A0='A0'
Q='HD4-Oracle'
H='HD4-T'
N='Narrow896'
C='Cosine22+KD'
ROOTS={A0:BASE/'runs/formal',Q:ORACLE/'runs/formal/Qwen-HD4-Oracle',H:HD/'runs/HD4_T/formal',
       N:NARROW/'runs/formal',C:COS/'runs/formal'}
STEPS={65_536_000:250,262_144_000:1000,524_288_000:2000,1_000_341_504:3816,3_000_500_224:11446}

def build(out, verify=True):
    rows=[]
    def add(model,tokens,step,ck,meta,loss=None,source='same_run'):
        j=json.loads(meta.read_text()) if meta.is_file() else {}
        expected=next((x['sha256'] for x in j.get('files',[]) if x['path']=='state.pt'),None)
        if expected is None and ck is not None and ck.with_suffix(ck.suffix+'.AOSS_ARCHIVED.json').is_file():
            side=json.loads(ck.with_suffix(ck.suffix+'.AOSS_ARCHIVED.json').read_text())
            expected=side.get('sha256') or side.get('source_sha256')
        tag=f'{model.replace("+","_")}_{tokens}'
        rows.append(dict(tag=tag,model=model,tokens=tokens,step=step,checkpoint=str(ck) if ck else None,
                         metadata=str(meta),loss=str(loss) if loss and loss.is_file() else None,
                         source=source,available=bool(ck and ck.is_file()),manifest_sha256=expected))
    for model in (A0,Q,N,C):
        root=ROOTS[model]
        for tok,step in MILE.items():
            ck=root/'milestones'/f'token_{tok:012d}'
            if model==A0:
                options=[ORACLE/'references/A0'/f'positions_{step:06d}.npz',OLD/f'positions_{step:06d}.npz']
                loss=next((p for p in options if p.is_file()),None)
            else:loss=root/f'positions_{step:06d}.npz'
            add(model,tok,step,ck/'state.pt',ck/'manifest.json',loss)
    for tok,step in ((52_428_800,200),(262_144_000,1000)):
        root=A0_R03/'milestones'/f'token_{tok:012d}'
        add(A0,tok,step,root/'state.pt',root/'manifest.json',OLD/f'positions_{step:06d}.npz','R03 historical')
    for tok,step in STEPS.items():
        root=ROOTS[H]
        ck=root/'checkpoints'/f'step_{step:06d}.pt'
        add(H,tok,step,ck,ck.with_suffix('.json'),root/f'positions_{step:06d}.npz')
    missing=dict(tag='HD4-Oracle_62652416',model=Q,tokens=62652416,step=239,checkpoint=None,metadata=None,
                 loss=None,source='no retained checkpoint at early training peak',available=False,manifest_sha256=None)
    rows.append(missing)
    def check(row):
        if row['available']:
            path=Path(row['checkpoint'])
            actual=digest(path) if verify else row['manifest_sha256']
            expected=row['manifest_sha256']
            if expected and actual and actual!=expected:
                raise ValueError(f'State SHA256 mismatch {path}')
            row.update(sha256=actual,bytes=path.stat().st_size)
            print(row['tag'],row['bytes'],actual,flush=True)
        else:
            row.update(sha256=None,bytes=None)
        if row['loss']:
            row['loss_sha256']=digest(row['loss'])
        return row
    rows=sorted(rows,key=lambda x:(x['model'],x['tokens']))
    with ThreadPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(check,rows))
    (out/'checkpoints.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--paths-only',action='store_true')
    a=p.parse_args();build(a.out,not a.paths_only)
