"""Resolve quota type and card count from the scheduler immediately before submitting."""
import json
import subprocess
import sys

INACTIVE={'SUCCEEDED','FAILED','STOPPED','CANCELED','SUSPENDED','COMPLETED'}
def profile(item):
    kind=item.get('scheduling',{}).get('quota_type','UNKNOWN')
    cards=sum(int(r.get('total_replicas',1)) *
              sum(max(1,int(s.get('replicas',1)))*int(s['requests'].get('nvidia.com/gpu',s['requests'].get('device',0)))
                  for s in r['resource_spec'])
              for r in item.get('roles',[]))
    return dict(name=item['name'],display_name=item['display_name'],state=item['state'],
                quota_type=kind,devices=cards)
def check(rows,request):
    for r in rows:
        assert r['quota_type'] in ('SPOT','RESERVED','PREEMPTIBLE') and r['devices']>0,r
    reserve=sum(r['devices'] for r in rows if r['quota_type']=='RESERVED')
    ourspot=sum(r['devices'] for r in rows if r['quota_type']!='RESERVED' and r['display_name'].startswith('ce16-'))
    assert reserve+(4 if request.endswith('-reserved') else 0)<=4,rows
    assert ourspot+(2 if request.endswith('-spot') else 0)<=2,rows
if __name__=='__main__':
    helper,request=sys.argv[1:3]
    out=[]
    for r in json.load(sys.stdin):
        if r['state'] in INACTIVE:continue
        job=json.loads(subprocess.check_output([sys.executable,helper,'--workspace','share','jobs','describe','-o','json',r['name']]))
        assert job['name']==r['name']
        if job['state'] not in INACTIVE:out.append(profile(job))
    print(json.dumps(out),flush=True)
    check(out,request)
