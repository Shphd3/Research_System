from types import SimpleNamespace
import train,measure,json,torch,numpy as np

def test_raw_text_zeros_not_masked(monkeypatch,tmp_path):
    for mod in (train,measure):monkeypatch.setattr(mod,"ROOT",tmp_path)
    folder=tmp_path/'corpus_scale'
    folder.mkdir()
    data=np.array([[0,0,1,2,3],[1,0,0,0,0],[3,2,1,0,0]],dtype=np.uint16)
    for name in ('dev','train'):np.save(folder/(name+'.npy'),data)
    np.save(folder/'groups.npy',np.arange(4))
    (folder/'manifest.json').write_text(json.dumps(dict(kind='text',train=3,span=4,vocab=4)))
    c=train.config('corpus_scale','dense',1,SimpleNamespace(rows=0,batch=2,dim=32,rank=0,layers=1,heads=8,
                    lr=None,epochs=1,stats=True,smoke=False,dev=0))
    assert c['is_text'] and c['arch']['heads']==8
    x,inc,h=train.prepare(c,'cpu')
    assert list(inc)==[8,4] and x.shape==(3,5)
    y,g,m=measure.datasets('corpus_scale','dev','cpu')
    assert m is None and torch.equal(y,torch.tensor(data.astype('int64')))
    assert g.size()==(4,)
