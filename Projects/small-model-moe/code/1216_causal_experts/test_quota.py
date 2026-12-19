import pytest
from quota import profile,check

def test_reserved_and_spot_are_counted_separately():
    def row(kind,n,name='ce16-next',replicas=1):
        return profile(dict(name='id',display_name=name,state='RUNNING',scheduling=dict(quota_type=kind),
                            roles=[dict(total_replicas=replicas,resource_spec=[dict(requests={'nvidia.com/gpu':str(n)})])]))
    live=[row('RESERVED',2,'prior',2),row('SPOT',2)]
    check(live,'test')
    assert live[0]['devices']==4
    for request in ('5090-4-reserved','5090-2-spot'):
        with pytest.raises(AssertionError):check(live,request)
    check(live[1:],'5090-4-reserved')
    check(live[:1],'5090-2-spot')
    with pytest.raises(AssertionError):check([row('RESERVED',1,'other')],'5090-4-reserved')
    with pytest.raises(AssertionError):check([row('UNKNOWN',1)],'5090-2-spot')


def test_queued_resources_remain_charged():
    item=dict(name='i',display_name='ce16-pending',state='STARTING',scheduling=dict(quota_type='SPOT'),
              roles=[dict(total_replicas=1,resource_spec=[dict(replicas=0,requests={'device':'2'})])])
    assert profile(item)['devices']==2
    check([profile(item)],'5090-4-reserved')
    with pytest.raises(AssertionError):check([profile(item)],'5090-2-spot')

