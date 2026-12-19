from work_budget import main_cost

def test_standard():
    def calc(name):
        return main_cost(dict(arm=name,vocab=512,dim=128,layers=2,span=35,rank=64,heads=4))[0]
    b=calc('dense')
    m=calc('fair_top_plain_bal_dense')
    a=calc('grouped_8_top_plain_bal_soft_dense')
    mac=2*(4*128**2+3*128*384+36*128)+128*512
    assert b['active_mac']==mac and b['active_train_mac']==mac*3
    assert m['active_mac']==mac+128*4 and m['masked_mac']==mac+128*4+3*128*384
    assert a['active_mac']==m['active_mac']+128*4*7
    p=calc('fair_top_plain_bal_study_post_4_64_gridpast1')
    q=calc('fair_top_plain_bal_study_count_4_64_gridpast1')
    assert abs((p['masked_mac']-q['masked_mac'])-512*64*34/35)<1.e-6
    assert abs((p['masked_train_mac']-q['masked_train_mac'])-2*512*64*34/35)<1.e-6

