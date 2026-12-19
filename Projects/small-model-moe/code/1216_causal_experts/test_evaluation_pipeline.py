"""Use fabricated observations only. Confirm the scoring pipeline before opening held-out data."""
import numpy as np
import torch,pytest
from confirm import score,causality,cloze_stats
from real_results import Measures
from transfer import create
from measure import summarize_text
from util import save

@pytest.mark.parametrize("arm",['intra_total_bal_dense','intra_active_bal_gridpast1','risk_public_10_gridpast1','switch_4_fact_k8_avoid16_temp50','lex_free_gridpast1','cplm','hybrid_4_16_p60_learn_gridpast1','risk_all_10_study_select_4_64_gridpast1','study_surprise_4_64_gridpast','risk_all_10_salient_learn_4_32_gridpast1','risk_all_10_adaptive_dual_4_32_gridpast1','risk_all_10_queries_temp_diff_4_32_gridpast1'])
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
def test_mixed_score(tmp_path,arm):
    rng=np.random.default_rng(253)
    torch.manual_seed(331)
    docs=rng.integers(0,257,(9,129))
    layout=np.array([[120,125,i%2] for i in range(len(docs))])
    groups=np.arange(257)%5
    spans=np.array([[0,3,5,0,0],[1,2,4,1,0],[5,2,5,11,1],[6,3,5,1,1],[8,2,4,900,0]])
    m=create(arm,dim=32,vocab=257,rank=16,layers=2,heads=4,span=128).cuda().eval()
    x=torch.tensor(docs,device='cuda')
    assert causality(m,x,-.5)<1.e-5
    stats=Measures(docs,spans,layout,groups)
    stats.add_novel_choice()
    b=-.5 if 'gridpast' in arm or arm=='cplm' else 0.
    result,e=score(m,x,b,batch=3,rare=torch.tensor(groups>=2,device='cuda'))
    cl,_=score(m,x,b,layout=torch.tensor(layout,device='cuda'),batch=3)
    assert e<1.e-4
    np.savez(tmp_path/'text.npz',**result)
    np.savez(tmp_path/'cloze.npz',**cl)
    save(tmp_path/'metrics.json',dict(text={k:summarize_text(dict(loss=result[k+'_loss'],seen=stats.seen,bucket=stats.b))
                                            for k in ['raw','cal','base','fixed']},cloze=cloze_stats(cl,layout)))
    t,c,meta=stats.score(tmp_path)
    assert np.allclose(t[:,:,-1],t[:1,:,-1])
    assert meta['novel']['raw_allocation_nll']>=0.
    assert meta['novel']['cal_allocation_nll']<=meta['novel']['raw_allocation_nll']+1e-6
