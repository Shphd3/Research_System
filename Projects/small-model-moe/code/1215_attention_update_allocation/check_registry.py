"""Read-only artifact digest audit for all stages, including interrupted work."""
import subprocess,json,sys,csv,concurrent.futures
from pathlib import Path
from register import REPO,ROOT,sha

def verify(p):
    z=json.loads(p.read_text())
    assert p.stem==z['id'] and len(z['members'])==z['member_count']
    assert sha(REPO/z['protocol'])==z['protocol_sha256']
    fail=[]
    size=0
    for x in z['members']:
        f=Path(x['path'])
        if not f.is_file() or f.stat().st_size!=x['bytes'] or sha(f)!=x['sha256']:
            fail.append(str(f))
        if x.get('meta') and sha(Path(x['meta']))!=x['meta_sha256']:
            fail.append(x['meta'])
        size+=x['bytes']
    print('verified',p.stem,z['member_count'],len(fail),fail[:3],flush=True)
    return dict(asset=p.stem,digest=sha(p),members=z['member_count'],bytes=size,bad=len(fail))

def main():
    scratch=ROOT/'reviews'
    assets=sorted((ROOT/'registry').glob('*.json'))
    names=[a.stem for a in assets]
    for src in ['assets','parents']:
        names.extend(a['id']for a in json.loads((ROOT/f'inputs/{src}.json').read_text())['assets'])
    assert len(set(names))==len(names)==40
    command=[sys.executable,'-B','tools/check_assets.py','--strict','--json']
    with (scratch/'strict_final.json').open('w') as f:
        subprocess.run(command+sum((['--asset',a]for a in names),[]),stdout=f,check=True,cwd=REPO)
    for p in [ROOT/'registered/approval.sha256', ROOT/'inputs/identity.sha256',*sorted((ROOT/'registered').glob('*/code.sha256'))]:
        subprocess.run(['sha256sum','--check','--status',str(p)],cwd=REPO if p.name=='approval.sha256'else p.parent,check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(verify,assets))
    with (scratch/'registry_integrity.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    print('strict',len(names),'manifests',len(assets),{k:sum(r[k] for r in rows) for k in ('members','bytes','bad')})
    assert sum(r['bad'] for r in rows)==0
if __name__=='__main__':main()
