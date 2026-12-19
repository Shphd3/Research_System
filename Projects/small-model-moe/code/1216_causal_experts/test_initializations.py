import torch,pytest
from transfer import create
@pytest.mark.parametrize('r',[32,64])
@pytest.mark.parametrize('readout',['dense','gridpast1'])
def test_reciprocal_scaling(r,readout):
    def make(mode):
        torch.manual_seed(3817)
        return create(f'lex_{mode}{r}_{readout}',vocab=79,dim=32,rank=16,layers=2,heads=4,span=30)
    a=make('r');b=make('small')
    x=torch.randint(0,79,(4,22))
    assert torch.equal(a.lex_code,b.lex_code*32)
    assert torch.equal(a.lex_proj.weight*32,b.lex_proj.weight)
    assert torch.equal(a.read(x),b.read(x))
    assert torch.equal(a(x,x),b(x,x))

def test_change_only_initial_surprise():
    def get(a):
        torch.manual_seed(8624)
        return create(f'queries_{a}_diff_4_32_gridpast1',vocab=73,dim=32,layers=2,rank=16,heads=4,span=35)
    m=get('sig')
    for variant,value in [('plus',.2),('minus',-.2)]:
        n=get(variant)
        assert n.query_write_a.requires_grad and n.query_write_b.requires_grad
        assert n.query_write_a.item()==pytest.approx(value)
        assert all(torch.equal(n.state_dict()[k],v) for k,v in m.state_dict().items() if k!='query_write_a')

