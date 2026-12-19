"""Partial evidence. Equal-world averages with checks against row-wise predictions and checkpoint records."""
from util import *
import csv,sys

def read(w,tag0):
    group=ROOT/f'{tag0}_w{w}'
    audit=ROOT/f'{tag0}_w{w}_eval_swap'
    f=ROOT/f'corpus_partial{w}'
    for src in [audit,group,f]:
        assert all(sha(src/k)==v for k,v in json.load(open(src/'manifest.json'))['files'].items())
    tb=json.load(open(f/'truth.json'))
    items=np.asarray(tb['item_default_color'])
    tr=np.load(f/'train.npy');mt=np.load(f/'train_meta.npy')
    table=np.asarray(tb['group_color_map']);ids=np.asarray(tb['color_vocab_ids'])
    ev=np.load(f/'eval_meta.npy')
    assert set(ev[ev[:,0]==4,3])==set(tb['hard_eval_items'])
    assert not set(tb['hard_eval_items']).intersection(mt[mt[:,2]>=8,3])
    res=json.load(open(audit/'swap.json'))
    rows=[]
    for arm,r in res.items():
        tag=f's{1800+w}_{arm}'
        m=json.load(open(group/tag/'metrics.json'))
        assert (m['seed']==1800+w and m['checkpoint']['tokens']==m['budget']==m['tensorboard']['last_token'])
        b=r['baseline']
        z=np.load(audit/(tag+'_pred.npz'))
        good=z['pred']==z['answer']
        mask=z['task'][::2]==4
        assert mask.sum()==512 and len(good)==7680
        hits=int((good[::2]&good[1::2])[mask].sum())
        assert hits/512==b['hard_change']['pair']
        row=dict(world=w,arm=arm,params=m['params'],targets=m['budget'],steps=m['updates'],
                 tps=m['tokens_per_second'],train_sec=m['train_seconds'],peak_GB=m['peak_GB'],
                 hits=hits,n=512,pair=b['hard_change']['pair'],hard=b['hard_change']['acc'],common=b['common']['acc'],
                 hard_default=b['hard_default']['pair'],regular=b['rare_change']['pair'],default=b['rare_default']['pair'],
                 nll=b['nll'],restore=r['base_defaults_hard'],off_high=r['base_high'],hard_ce=b['hard_change']['nll'])
        if 'answers' in r:
            z=np.load(audit/(tag+'_graft.npz'))
            for k in ('same','other','same_shape_only','other_shape_only','uniform','hard_top','rotate','off','self'):
                assert (z[k]==z['answer']).mean()==r['answers'][k]['original']
                row[k]=r['answers'][k]['original']
            row['follow']=r['answers']['other']['donor_rule']
            assert row['follow']==(z['other']==z['other_target']).mean()
            assert np.array_equal(ev[ev[:,0]==4],z['meta'])
            q=z['meta'];unseen=items[q[:,3]]
            assert all(c not in tb['train_colors'][idx-8] for c,idx in zip(unseen,q[:,2]))
            s=mt[z['donor_same']];d=mt[z['donor_other']]
            for tmp in [d,s]:
                assert all(np.all(tmp[:,i]!=q[:,i]) for i in [2,3,6])
            assert np.all(s[:,4]==q[:,4]) and np.all(d[:,4]!=q[:,4])
            assert np.all(ids[table[d[:,4],unseen]]==z['other_target'])
            select=(items[d[:,3]]!=unseen)&np.array([c not in tb['train_colors'][idx-8] for c,idx in zip(unseen,d[:,2])])
            assert np.array_equal(select,np.array([r[5]!=y[5] and tb['item_default_color'][r[3]] not in tb['train_colors'][y[2]-8] for r,y in zip(q,d)]))
            donor_label=tr[z['donor_other'],d[:,1]]
            assert np.all(donor_label[select]!=z['other_target'][select])
            assert np.all(ids[table[d[:,4],items[d[:,3]]]]==donor_label)
            row.update(strict_n=int(select.sum()),strict_hits=int((z['other']==z['other_target'])[select].sum()),
                       strict=float((z['other']==z['other_target'])[select].mean()),
                       copy_donor=float((z['other']==donor_label)[select].mean()),
                       keep_high=r['public_gate'][0],keep_change=float(z['gate'][:,0].mean()),
                       top_prob=float(z['gate'].max(-1).mean()),
                       coverage_success=int(row['common']>=.99 and row['restore']>=.99 and
                                            min(row['follow'],row['same'],row['pair'])>=.9))
        rows.append(row)
    for key in ['stream_sha256','trunk_sha256','budget','updates']:
        assert len({json.load(open(p))[key] for p in group.glob('s*/metrics.json')})==1
    return rows

def summarize(tag,start,count,arms):
    rows=[r for w in range(start,start+count) for r in read(w,tag)]
    assert len(rows)==count*arms
    out=ROOT/(tag+'_summary')
    out.mkdir()
    sm={}
    def array_stat(x):
        return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),lo=float(x.min()),hi=float(x.max()))
    for arm in sorted(set(r['arm'] for r in rows)):
        keep=[r for r in rows if r['arm']==arm]
        assert len(keep)==count
        sm[arm]={k:array_stat(np.array([r[k] for r in keep])) for k in keep[0] if k not in ('arm','world')}
        print(arm,[round(r['pair']*100,1) for r in keep],*[k+' '+str(round(sm[arm][k]['mean'],5)) for k in
              ['pair','common','restore','same','follow','uniform','hard_top','strict','nll','train_sec'] if k in sm[arm]])
    shutil.copy(HERE/'partial_results.py',out/'partial_results.py')
    save(out/'summary.json',sm)
    with (out/'worlds.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(max(rows,key=len)));writer.writeheader();writer.writerows(rows)
    seal(out,dict(kind=tag+' summary',replications=count,unit='independent synthetic worlds'))
if __name__=='__main__':summarize(sys.argv[1],*map(int,sys.argv[2:]))

