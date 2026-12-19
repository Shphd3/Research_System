"""Freeze native source dependencies and the target before dry run."""
from a0_inputs import *

def build(variant,tag,**extra):
    lines=[]
    for rel in ('moe_baseline','vendor/dense_sae'):
        for p in sorted((OLD/rel).glob('*.py')):
            lines.append(sha(p)+'  native/'+str(p.relative_to(OLD))+'\n')
    digest=hashlib.sha256(''.join(lines).encode('ascii')).hexdigest()
    job=dict(offline='a0_scale',variant=variant,models=[dict(label=variant)],worlds=[17],
            data='a0',shared_data=True,extra_assets=INPUTS,native_code=digest,train=config(variant),**extra)
    dest=HERE/'recipes'/(tag+'.json')
    assert not dest.exists()
    save(dest,job)
    print(tag,digest,sha(dest))
if __name__=='__main__':build(*sys.argv[1:])

