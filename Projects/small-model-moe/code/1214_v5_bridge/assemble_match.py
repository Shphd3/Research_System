"""Logical views only. The raw failed attempt and the 7 recovered streams keep their original paths."""
from natural_stream import WORK,sha,dump
import json
a=WORK/'matchFit1';b=WORK/'matchFit2';v=WORK/'matchCombined'
v.mkdir()
paths={'index.json':a,'chosen.json':a,'complete.json':b,'trial_14301':a,**{f'trial_{i}':b for i in range(14302,14309)}}
for file,root in paths.items():
    p=root/file
    assert p.exists()
    if p.is_dir():
        r=json.load(open(p/'transfer.json'))
        assert r['sha']==sha(p/'transfer.npz')
    (v/file).symlink_to(p,target_is_directory=p.is_dir())
dump(v/'lineage.json',{f:str(p/f) for f,p in paths.items()})
