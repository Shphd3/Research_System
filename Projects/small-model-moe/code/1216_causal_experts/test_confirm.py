"""Independent checks on constructed examples only."""
import torch,pytest
from confirm import move_prior,score
from transfer import create

@pytest.mark.parametrize('arm',['dense','one','gridpast1','cplm','agree_basis_8_mix_gridpast1'])
def test_adjusted_distribution(arm):
    m=create(arm,dim=32,layers=1,vocab=67,rank=16,heads=4,span=30)
    x=torch.randint(0,67,(4,15))
    parts=m.predict(x)
    dist=m.distribution(parts,x)
    base=parts[0].exp()
    b=-1.35
    corrected=m.distribution(move_prior(parts,b),x)
    if parts[1] is None:assert torch.equal(corrected,dist)
    else:
        tau=torch.tensor(b).exp()
        share=parts[1][...,:1]
        manual=((1-tau)*share*base+tau*dist)/((1-tau)*share+tau)
        assert torch.allclose(manual,corrected,atol=1.e-6)
        # For next words absent from the prefix, only the public component can emit them.
        absent=~torch.nn.functional.one_hot(x,num_classes=67).cumsum(1).bool()
        assert torch.all(corrected[absent]>=dist[absent]-1e-7)
    assert torch.allclose(corrected.sum(-1),torch.ones_like(x).float(),atol=1.e-6)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA only')
def test_cloze_prefix_likelihood():
    torch.manual_seed(44)
    m=create('gridpast1',dim=32,layers=1,vocab=67,rank=16,heads=4,span=32).cuda().eval()
    doc=torch.randint(0,67,(6,17),device='cuda')
    layout=torch.tensor([[6,9],[5,10],[12,17],[8,9],[12,16],[2,7]],device='cuda')
    record,_=score(m,doc,-.25,batch=3)
    full,_=score(m,doc,-.25,layout=layout,batch=3)
    for j,(a,b) in enumerate(layout.tolist()):
        for kind in ('raw','cal','base'):
            assert abs(record[kind+'_loss'][j,a-1:b-1].sum()-full[kind+'_loss'][j])<1.e-5
            good=(record[kind+'_top'][j,a-1:b-1]==doc[j,a:b].cpu().numpy()).all()
            assert good==full[kind+'_hit'][j]


def test_unseen_rare_decomposition():
    from confirm import novel_position
    torch.manual_seed(35)
    m=create('gridpast1',dim=32,layers=1,vocab=67,rank=16,heads=4,span=32)
    x=torch.randint(0,67,(4,16));y=torch.randint_like(x,0,67)
    rare=torch.arange(67)%2==1
    b,g,a=m.predict(x)
    result=novel_position(b,x,y,rare)
    p=m.distribution((b,g,a),x)
    for i in range(len(x)):
        for t in range(x.shape[1]):
            ok=rare.clone();ok[x[i,:t+1]]=False
            if ok[y[i,t]]:
                assert torch.allclose(b[i,t,y[i,t]]-result['novel_logmass'][i,t],p[i,t,y[i,t]].log()-p[i,t,ok].sum().log(),atol=1e-5)
                assert result['novel_top'][i,t]==p[i,t].masked_fill(~ok,0.).argmax()
                assert result['novel_rank'][i,t]==1+(p[i,t,ok]>p[i,t,y[i,t]]).sum()

