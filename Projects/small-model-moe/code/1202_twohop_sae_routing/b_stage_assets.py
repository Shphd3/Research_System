"""Stage only the locally registered model and two official SAE layers to the shared mount."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,os,shutil
src=Path('/mnt/bucket/109_cache_dir/model_cache/Qwen')
dst=Path('/data/250010109/MoE_Router/experiments/1202_twohop_sae_routing/B/staged')
names=['Qwen3.5-2B-Base','SAE-Res-Qwen3.5-2B-Base-W32K-L0_50']
paths=list((src/names[0]).glob('*'))+[src/names[1]/x for x in ('config.json','layer12.sae.pt','layer15.sae.pt')]
def stage(p):
    rel=p.relative_to(src);q=dst/rel;q.parent.mkdir(parents=True,exist_ok=True)
    tmp=q.with_suffix(q.suffix+'.partial');h=hashlib.sha256()
    with p.open('rb') as f,tmp.open('wb') as out:
        while buf:=f.read(16<<20):out.write(buf);h.update(buf)
    out_hash=hashlib.sha256()
    with tmp.open('rb') as f:
        while buf:=f.read(16<<20):out_hash.update(buf)
    assert out_hash.digest()==h.digest()
    os.replace(tmp,q);print(str(rel),q.stat().st_size,flush=True)
    return dict(src=str(p),staged=str(q),sha256=h.hexdigest(),size=q.stat().st_size)
with ThreadPoolExecutor(6) as ex:rows=list(ex.map(stage,[p for p in paths if p.is_file()]))
(dst/'checksums.json').write_text(json.dumps(rows,indent=2))
