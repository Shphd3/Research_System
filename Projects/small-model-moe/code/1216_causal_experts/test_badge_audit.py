import torch,pytest,numpy as np
from transfer import create
from badge_audit import reverse_query,switches
import data_badge as db

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
def test_query_interventions(tmp_path):
    path=db.build(tmp_path/'p',97,32,48,24)
    x=torch.tensor(np.load(path/'dev.npy').astype('int64'),device='cuda')
    meta=torch.tensor(np.load(path/'dev_meta.npy'),device='cuda')
    assert torch.equal(reverse_query(reverse_query(x,meta,path),meta,path),x)
    for kind in ('count','post','signal','select','static'):
        m=create(f'study_{kind}_4_64_gridpast1',vocab=len(db.VOCAB),layers=2,dim=32,heads=4,span=35,rank=16).cuda().eval()
        data,stats=switches(m,(x,None,meta),path,16)
        assert np.array_equal(data['raw'],data['uniform'])
        assert np.array_equal(data['raw'],data['read'])
        if kind=='count':assert np.max(data['sum_diff'])<1e-5
        if kind in ('signal','select'):assert stats['odd_amp']>0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
@pytest.mark.parametrize('head',['salient_learn','adaptive_dual','adaptive_context','queries_temp_diff','queries_fixed_lag'])
def test_salient_readout(tmp_path,head):
    torch.manual_seed(31)
    path=db.build(tmp_path/'p',83,32,48,24)
    x=torch.tensor(np.load(path/'dev.npy').astype('int64'),device='cuda')
    meta=torch.tensor(np.load(path/'dev_meta.npy'),device='cuda')
    m=create(head+'_4_32_gridpast1',vocab=len(db.VOCAB),layers=2,dim=32,heads=4,span=35,rank=16).cuda().eval()
    data,stats=switches(m,(x,None,meta),path,16)
    assert np.array_equal(data['raw'],data['replay'])
    assert data['read_values'].shape==(48,5)
    assert stats['odd_amp']>0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
@pytest.mark.parametrize('head',['lean_error_map_1','aligned_fair_top_plain_bal_lean_novel_lag_8','lean_free_direct_4','lean_debias_low_8'])
def test_single_projection(tmp_path,head):
    torch.manual_seed(31)
    path=db.build(tmp_path/'p',83,32,48,24)
    x=torch.tensor(np.load(path/'dev.npy').astype('int64'),device='cuda')
    meta=torch.tensor(np.load(path/'dev_meta.npy'),device='cuda')
    m=create(head+'_gridpast1',vocab=len(db.VOCAB),layers=2,dim=32,heads=4,span=35,rank=16).cuda().eval()
    with torch.no_grad():m.lean_w.weight.normal_(0,.2)
    data,stats=switches(m,(x,None,meta),path,16)
    assert np.array_equal(data['raw'],data['replay'])
    if head.endswith('_1'):assert np.array_equal(data['raw'],data['same_total'])
    assert stats['odd_amp']>0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
@pytest.mark.parametrize('pool',['center','raw','tied'])
def test_assoc_audited(tmp_path,pool):
    torch.manual_seed(373)
    path=db.build(tmp_path/'p',83,32,48,24)
    x=torch.tensor(np.load(path/'dev.npy').astype('int64'),device='cuda')
    meta=torch.tensor(np.load(path/'dev_meta.npy'),device='cuda')
    m=create('assoc_select_both_'+pool+'_8_32_gridpast1',vocab=len(db.VOCAB),layers=2,dim=32,heads=4,span=35,rank=16).cuda().eval()
    data,stats=switches(m,(x,None,meta),path,16)
    assert np.array_equal(data['raw'],data['replay'])
    assert np.array_equal(data['read'],data['same_total'])
    assert data['query'].shape==(48,8)
    assert stats['odd_amp']>0

