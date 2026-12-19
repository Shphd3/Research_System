"""Independent re-count of all answer and counterfactual pairs in the badge worlds."""
from util import *
from real_results import verify,dump
import csv,sys,os
FIRST=int(os.environ.get("FIRST_WORLD","11"))
def get(tag,w,epochs):
    source=ROOT/(os.environ.get('BADGE_PREFIX','corpus_badge')+str(w))
    run=ROOT/f'{tag}_w{w}'
    audit=ROOT/(run.name+'_eval_badge')
    for d in (source,run,audit):verify(d)
    man=json.load(open(audit/'manifest.json'))
    assert man['split']=='eval' and man['stage']==run.name
    assert man['parent']==sha(run/'manifest.json') and man['data']==source.name
    seq=np.load(source/'eval.npy');meta=np.load(source/'eval_meta.npy')
    truth=json.load(open(source/'truth.json'));vocab=json.load(open(source/'vocab.json'))
    gold=seq[:,34]
    assert np.array_equal(np.sort(seq[::2,:34]),np.sort(seq[1::2,:34]))
    assert np.all(seq[:,:34]!=gold[:,None])
    mask=meta[:,0]
    assert np.array_equal(mask[::2],mask[1::2])
    assert np.array_equal(np.bincount(mask),[4096,4096,4096])
    flip=np.arange(len(seq))^1
    opposite=[]
    for x,t in zip(seq,meta):
        q='badge' if vocab[x[31]]=='flag' else 'flag'
        if not t[0]:other=truth['default_animals'][q]
        else:
            tools=[vocab[x[j]] for j in [9,15,21,27] if vocab[x[j]] not in truth['profession_tools'][vocab[x[j-3]]]]
            assert len(tools)==1
            other=truth[q+'_map'][tools[0]]
        opposite.append(vocab.index(other))
    assert np.all(gold!=opposite)
    def rate(pred,y,sub):
        hits=(pred==y).reshape(-1,2).all(1)
        return float(hits[sub[::2]].mean())
    common=set()
    scores=[]
    for c in csv.DictReader(open(audit/'scores.csv')):
        leaf=run/c['tag'];met=json.load(open(leaf/'metrics.json'))
        assert int(c['seed'])==met['seed']==w+2000
        assert met['updates']==1024*epochs
        assert met['budget']==met['checkpoint']['tokens']==met['tensorboard']['last_token']==65536*35*epochs
        assert met['checkpoint']['sha256']==sha(leaf/'final.pt')
        common.add((met['stream_sha256'],met['trunk_sha256']))
        rec=dict(world=w,**{k:c[k] for k in ('arm','params','targets','seed')},nll=float(c['nll']))
        pred=np.load(audit/(c['tag']+'_pred.npz'))
        assert np.array_equal(pred['answer'],gold) and np.array_equal(pred['task'],mask)
        assert np.isclose(rec['nll'],pred['loss'].sum()/pred['targets'].sum())
        for j,k in enumerate(('regular','badge','flag','odd')):
            rec[k]=rate(pred['pred'],gold,mask==j if j!=3 else mask>0)
            assert rec[k]==float(c[k])
        if c['read']:
            f=np.load(audit/(c['tag']+'_factors.npz'))
            assert np.array_equal(f['raw'],pred['pred']) and np.array_equal(f['replay'],pred['pred'])
            assert np.array_equal(f['query_answer'],opposite)
            for k in ('off','uniform','rotate','alternate','read','write'):
                y=opposite if k in ('alternate','read') else gold[flip] if k=='write' else gold
                rec[k]=rate(f[k],y,mask>0)
                assert rec[k]==float(c[k])
            if c['correct_write']:rec['correct_write']=float(c['correct_write'])
            for k in ('sharewrite','swapwrite','only_gain','only_flat','only_block','only_active','only_amount'):
                if c.get(k):
                    rec[k]=rate(f[k],opposite if k in ('only_gain','only_block','only_active','only_amount') else gold,mask>0)
                    assert rec[k]==float(c[k])
            if c.get('same_total'):
                rec['same_total']=rate(f['same_total'],opposite,mask>0)
                assert rec['same_total']==float(c['same_total'])
            if tag=='s65' and '_study_select_1_128_' in c['arm'] and 'same_total' not in rec:
                # One positive scalar. Exchanging the direction at fixed total
                # is exactly identity. Use the verified unmodified replay,
                # against the alternative answer, never the raw changed gate.
                u,v=f['read_values'],f['read_changed']
                assert u.shape==v.shape==(len(gold),1) and u.min()>0 and v.min()>0
                assert np.array_equal((v/v.sum(-1,keepdims=True))*u.sum(-1,keepdims=True),u)
                rec['same_total']=rate(f['replay'],opposite,mask>0)
            read=rec.get('same_total',rec['read']) if tag in ('s60','s61','s63','s65') else rec['read']
            if tag in ('s60','s61','s63','s65'):assert 'same_total' in rec
            rec['pass_all']=int(min(rec['badge'],rec['flag'],read,rec['write'])>=.90 and rec['regular']>=.99)
        scores.append(rec)
    assert len(common)==1
    return scores,common.pop()
def main(tag,epochs):
    rows=[];seen=set();arms=None
    for w in range(FIRST,FIRST+8):
        group,pair=get(tag,w,epochs)
        if arms is None:arms=[r['arm'] for r in group]
        assert [r['arm'] for r in group]==arms and pair not in seen
        seen.add(pair);rows.extend(group)
    res=[]
    for arm in arms:
        group=[r for r in rows if r['arm']==arm]
        assert len(group)==8
        rec=dict(arm=arm,params=int(group[0]['params']),targets=int(group[0]['targets']),ordinary_pairs=16384,exception_pairs=32768)
        for k in group[0]:
            if k in ('world','arm','params','targets','seed'):continue
            vals=[b[k] for b in group]
            if k=='pass_all':rec['passed_worlds']=sum(vals)
            else:
                rec[k]=float(np.mean(vals))
                rec[k+'_min']=min(vals)
                rec[k+'_sd']=float(np.std(vals,ddof=1))
        res.append(rec)
        print(arm,*[k+'='+str(round(rec[k],4)) for k in ('regular','badge','flag','odd','off','uniform','read','write','passed_worlds') if k in rec])
    out=ROOT/(tag+'_summary');out.mkdir()
    shutil.copy(HERE/'badge_results.py',out)
    dump(out/'worlds.csv',rows);dump(out/'summary.csv',res)
    seal(out,dict(epochs=epochs,tag=tag,worlds=list(range(FIRST,FIRST+8))))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
