"""Read only selected scheduling fields from the existing workspace helper."""
import sys, json, os
d=json.load(sys.stdin)
if sys.argv[1]=='list':
    active=[{k:j.get(k) for k in ('name','display_name','state','create_time','complete_time')} for j in d
            if j.get('state') not in ['SUCCEEDED','FAILED','STOPPED','CANCELED','SUSPENDED','COMPLETED']]
    print(json.dumps({'inspected':len(d),'active':active},ensure_ascii=False,indent=2))
    if any('attention1215-' in j['display_name'] for j in active):
        sys.exit(44)
else:
    print(json.dumps({k:d.get(k) for k in ('name','display_name','state','create_time','start_time','complete_time','workspace_name','resource_pool','scheduling')},ensure_ascii=False,indent=2))
