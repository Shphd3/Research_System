"""New worlds for a single-start decision, with a paired orthogonal change of coordinates."""
from panels import prepare, BASE, HERE
from prefix_data import make
import numpy as np

CSEEDS={'dev':range(721601,721602),'confirm':range(722001,722017)}
CPANELS=('rewire','same','mixed')


def world(seed,case):
    parts=make(seed,'rewire' if case=='mixed' else case)
    if case=='mixed':
        rng=np.random.default_rng(seed+8713)
        rot,r=np.linalg.qr(rng.normal(size=(16,16)))
        rot*=np.sign(r.diagonal())
        assert np.allclose(rot.T@rot,np.eye(16))
        for obj in parts.values():
            for key in ['h','swap','style']:
                if key in obj:
                    before=obj[key]
                    obj[key]=(before@rot).astype(np.float32)
                    assert np.allclose(obj[key]@rot.T,before,atol=1.e-5)
        parts['test']['rotation']=rot
    return parts


if __name__=='__main__':
    prepare('robust_inputs',CSEEDS,CPANELS,world,
            [__file__,HERE/'prefix_data.py',HERE/'panels.py',BASE/'stress_data.py'])

