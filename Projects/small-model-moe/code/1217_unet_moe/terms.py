"""Accounting shared by training, independent replay and per-plan analysis."""
import numpy as np

def components(c):
    return {'balance':c['lb'],**({'teach':c['teacher']['weight']} if 'teacher' in c else {})}

def check_steps(c,rows):
    assert rows.ndim==2 and np.isfinite(rows).all()
    k=rows.shape[1]-4-int('teacher' in c)
    layers=c['arch']['depth'] if c['arch'].get('engine')=='per_layer' else 1
    assert k==layers*c['arch'].get('experts',4) and k>=2
    loads=rows[:,4:4+k]
    assert np.allclose(loads.reshape(len(rows),layers,-1).sum(-1),1,atol=1e-6) and loads.min()>=0
    obj=rows[:,0]+c['lb']*rows[:,1]
    if 'teacher' in c:
        assert rows[:,-1].min()>=-1.e-5
        obj=obj+c['teacher']['weight']*rows[:,-1]
    assert np.allclose(obj,rows[:,3],rtol=2e-6,atol=1e-5)
    return loads

def term_events(events,c):
    for axis in ('tokens','updates'):
        lm=events.Scalars(axis+'/train_lm_loss')
        assert len(lm)>0
        total=np.array([v.value for v in lm])
        for name,weight in components(c).items():
            a,b,d=[events.Scalars(f'{axis}/loss_component/{name}_{suffix}') for suffix in ('raw','weighted','coefficient')]
            values=[]
            for x,y,w,ref in zip(a,b,d,lm,strict=True):
                assert x.step==y.step==w.step==ref.step and np.isfinite([x.value,y.value,w.value]).all()
                assert abs(x.value*weight-y.value)<2.e-5 and abs(w.value-weight)<1.e-6
                values.append(y.value)
            total+=values
        if axis=='tokens':
            report=events.Scalars('tokens/train_total_loss')
            assert all(x.step==q.step and abs(x.value-y)<4.e-5 for x,y,q in zip(report,total,lm,strict=True))

