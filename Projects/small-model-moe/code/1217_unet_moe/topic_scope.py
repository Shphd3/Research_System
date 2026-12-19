"""Check exposure, identity and order of all fixed target topics without loading any text."""
from universal import *
import sys

def main(path):
    p=ROOT/'inputs/wiki';a=read(p/'assignments.json')
    x=np.load(p/'plans.npy');bank=np.load(p/'bank_index.npy')
    f=np.array([r['frequencies'] for r in a])
    background=len(np.load(p/'train.npy',mmap_mode='r'))-len(bank)
    assert len(a)==9 and background==65536
    d=np.r_[np.full(background,-1),bank['domain']][x]
    counts=np.stack([np.bincount(u+1,minlength=10) for u in d])
    assert np.array_equal(counts[:,1:],f) and np.all(counts[:,0]==background)
    assert np.all(x[:,:background]==np.arange(background))
    proof=[]
    for k in range(9):
        rows=np.where(f[:,k]==256)[0]
        pos=[np.flatnonzero(d[i]==k) for i in rows]
        assert len(rows)==3 and np.array_equal(pos,np.tile(pos[0],(3,1)))
        ids=x[rows[:,None],pos[0]]
        assert np.array_equal(ids,np.tile(ids[0],(3,1))) and len(np.unique(ids[0]))==256
        siblings=f[rows,3*(k//3):3*(k//3)+3].sum(1)-256
        assert np.array_equal(np.sort(siblings),[0,5120,5120])
        proof.append(dict(topic=k,rotations=rows.tolist(),extra=siblings.tolist(),positions=digest(pos[0]),identities=digest(ids[0])))
    save(Path(path),dict(checker=sha(Path(__file__)),manifest=sha(p/'manifest.json'),background=background,topics=proof))
    print(len(proof),'topics x 3 identical 256-row target streams and positions')
if __name__=='__main__':main(sys.argv[1])
