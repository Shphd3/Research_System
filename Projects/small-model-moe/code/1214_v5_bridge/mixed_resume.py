"""Keep the completed training stream from the failed readback. Use the committed indices in scores.npz."""
from mixed_match import *

def audit_open(d,db,spec,k):
    rec=json.load(open(d/'conditions.json'))
    assert rec['seed']==k and rec['settings']==[list(z) for z in spec]
    assert rec['sha']==sha(d/'scores.npz') and rec['state']==sha(d/'final.pt')
    z=dict(np.load(d/'scores.npz'))
    assert np.array_equal(z['indices'],make_stream(k,db))
    return z
def resume(folder,base,initial=False):
    d=WORK/folder;d.mkdir();seed()
    old=WORK/base; rows,db,samples,hashed=dataset()
    e=Native('qwen06',19,rows)
    txt,positions=endpoint_rows();ev=Native('qwen06',19,txt,model=e.ref)
    chosen=json.load(open(old/'chosen.json'))
    meta=json.load(open(old/'index.json'))
    assert samples==meta['samples'] and positions.tolist()==meta['positions']
    assert all(np.array_equal(a,meta['arrays'][k]) for k,a in db.items())
    assert meta['confirmed']==sha(Path(__file__).with_name('mixed_match.py'))
    RULES['shared']=''
    spec=[tuple(z) for z in chosen['settings'][:-1]]
    assert spec[3]==('all',.0016,.0016)
    setup_smoke(e,d/'native');rcheck(e,db,d/'reload')
    err=branch_check(e,db,spec,14301)
    dump(d/'start.json',dict(first=err,device=torch.cuda.get_device_name(),resume=sha(Path(__file__)),base=base,selection=sha(old/'chosen.json')))
    if initial:
        sub=old/'trial_14301'
        z=audit_open(sub,db,spec,14301)
        compare(e,ev,sub,db,spec,14301,z)
        dump(d/'verified.json',dict(stream=14301,original=sha(sub/'conditions.json'),transfer=sha(sub/'transfer.npz')))
        return
    assert (old/'trial_14301/transfer.json').is_file()
    for k in range(14302,14309):
        sub=d/f'trial_{k}'
        group(e,db,hashed,spec,'test',k,sub)
        z=audit_open(sub,db,spec,k)
        compare(e,ev,sub,db,spec,k,z)
        note('transfer',k,'done')
    dump(d/'complete.json',dict(trials=8,prior=14301,completed=7,fit=7,derived=1,train=16*T,transfer=512))
if __name__=='__main__':resume(sys.argv[1],sys.argv[2],len(sys.argv)>3)
