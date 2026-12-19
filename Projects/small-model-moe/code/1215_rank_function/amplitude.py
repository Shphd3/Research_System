"""Separate post hoc O-F/Q-F controls. Assert exact baseline and deletion replay."""
import evidence as ev
from cases import *
dest=RUN/'amplitude'
dest.mkdir(exist_ok=True)
ev.RUN=dest
old=ev.variants
def add(m):
    tests,info=old(m)
    tests=[k for k in tests if k[0] in ['base','QF','OF']]
    for key,_,_,layer,mat in tests[1:]:
        tests+=[(key,'rand',j,layer,mat)for j in range(8)]+[(key,'scale',0,layer,mat)]
    return tests,info
ev.variants=add
ev.main()
orig=np.load(RUN/'qa.npz')
extra=np.load(dest/'qa.npz')
assert (dest/'qa_targets.csv').read_bytes()==(RUN/'qa_targets.csv').read_bytes()
for j,key in enumerate(['base','QF','OF']):
    ref=orig['values'][np.flatnonzero(orig['tags'][:,0]==key)[0]]
    assert np.array_equal(extra['values'][j],ref)
import summarize
summarize.RUN=dest
summarize.OUT=dest
# add all primary controls for comparison using the same original outcomes
path=dest/'qa.npz';path.rename(dest/'extra.npz')
np.savez(path,values=np.vstack([orig['values'],extra['values'][3:]]),tags=np.vstack([orig['tags'],extra['tags'][3:]]))
summarize.qa()
q=[r for r in summarize.read(dest/'qa.csv') if r['name'] in ('QF','OF')]
write(OUT/'qa_amplitude.csv',q)
print('matched')
