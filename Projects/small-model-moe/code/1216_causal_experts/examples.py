"""Recompute one matched group of EVAL prefixes, with gates from training documents."""
import torch
from intervene import final_states
from transfer import create
from util import HERE,ROOT,json,np,save,seal,shutil

@torch.no_grad()
def run(strict=False,final=False):
    strict=strict or final
    tag='s1831_dual_4_fact_avoid16_geo' if strict else 's1811_dual_4_fact_lag9'
    folder=ROOT/('corpus_partial31' if strict else 'corpus_depot11')
    name='d16_w31' if strict else 'd8_w11'
    if final:
        name='d18_w61'
        tag='s1861_switch_4_fact_avoid16_temp50'
        folder=ROOT/'corpus_partial61'
    cp=torch.load(ROOT/name/tag/'final.pt',map_location='cpu',weights_only=False)
    m=create(**cp['config']['arch'])
    m.load_state_dict(cp['model'])
    m.cuda().eval()
    truth=json.loads((folder/'truth.json').read_text())
    vocab=json.loads((folder/'vocab.json').read_text())
    a=np.load(folder/'eval_meta.npy')
    b=np.load(folder/'train_meta.npy')
    x=np.load(folder/'eval.npy')
    z=np.load(folder/'train.npy')
    stored=np.load(ROOT/(name+'_eval_swap')/(tag+'_pred.npz'))
    def selection():
        for item in sorted(truth['hard_eval_items']):
            for template in range(4):
                candidates=[np.flatnonzero((a[:,3]==item)&(a[:,6]==template)&(a[:,4]==g)&(a[:,0]==s))
                            for s,g in [(0,0),(3,0),(4,1),(4,2),(4,3),(4,4)]]
                if all(len(c) for c in candidates):
                    return np.array([int(c[0]) for c in candidates])
    ix=selection()
    site=a[ix,2];p=int(a[ix[0],1])
    item=int(a[ix[0],3]);template=int(a[ix[0],6])
    assert np.unique(x[ix,:p],axis=0).shape[0]==6 and np.unique(np.delete(x[ix,:p],2,axis=1),axis=0).shape[0]==1
    assert not np.any((b[:,3]==item)&(b[:,2]>=8))
    # Require a different default color, avoiding a trivial copy even when the rule is right.
    eligible=np.ones(len(b),dtype=bool)
    if strict:
        c=truth['item_default_color'][item]
        assert all(c not in truth['train_colors'][i-8] for i in site[1:])
        unseen=[j+8 for j,seen in enumerate(truth['train_colors']) if c not in seen]
        eligible=np.isin(b[:,2],unseen)
    donors=np.array([np.flatnonzero(eligible&(b[:,4]==g)&~np.isin(b[:,2],site)&(b[:,3]!=item)&(b[:,6]!=template)&
                       (b[:,5]!=a[ix[0],5]))[0] for g in range(1,5)])
    num=len(ix)
    pos=torch.tensor(a[ix,1]-1,device='cuda')
    # Feed literal prefixes, without suffixes. Depot and item IDs appear only as input words.
    rows=torch.tensor(x[ix,:p].astype('int64'),device='cuda')
    h,g=final_states(m,rows,pos)
    others=[]
    for d in donors:
        L=int(b[d,1])
        doc=torch.tensor(z[d:d+1,:L].astype('int64'),device='cuda')
        others.append(final_states(m,doc,torch.tensor([L-1],device='cuda'))[1])
    dg=torch.cat(others)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        base=m.lm_head(h).float()
    def outcomes(weights):
        prob=m.correct(base,h,weights[:,1:]).softmax(1)
        return [dict(top=vocab[int(v.argmax())],p=float(v.max()),colors=v[truth['color_vocab_ids']].tolist())
                for v in prob]
    all_probs={'normal':outcomes(g),'off':outcomes(torch.zeros_like(g)),
               'hard':outcomes(torch.nn.functional.one_hot(g.argmax(1),5).float())}
    all_probs['base']=[dict(top=vocab[int(v.argmax())],p=float(v.max()),colors=v[truth['color_vocab_ids']].tolist())
                       for v in base.softmax(1)]
    for n,weights in enumerate(dg,1):
        all_probs['g'+str(n)]=outcomes(weights[None].expand_as(g))
    def prefix(arr,meta,r):
        return ' '.join(vocab[i] for i in arr[r,1:meta[r,1]]).replace(' ,',',').replace(' .','.')
    records=[]
    for i,j in enumerate(ix):
        answer=vocab[int(x[j,p])]
        info={k:rec[i] for k,rec in all_probs.items()}
        assert info['normal']['top']==vocab[stored['pred'][j]]
        records.append(dict(row=int(j),site=truth['depots'][site[i]],prefix=prefix(x,a,j),answer=answer,
                            group=int(a[j,4]),gate=g[i].tolist(),modes=info))
    transplants=[]
    for n,d in enumerate(donors):
        transplants.append(dict(row=int(d),site=truth['depots'][b[d,2]],prefix=prefix(z,b,d),answer=vocab[z[d,b[d,1]]],
                                group=int(b[d,4]),gate=dg[n].tolist(),expected=records[n+2]['answer']))
    out=ROOT/('d16_example' if strict else 'd8_example')
    if final:out=ROOT/'d18_example'
    out.mkdir()
    shutil.copy(HERE/'examples.py',out/'examples.py')
    # Recover observed input-output pairs at each shown depot directly from training.
    for rec,dep in zip(records+transplants,list(site)+list(b[donors,2])):
        where=np.flatnonzero(b[:,2]==dep)
        table={vocab[b[j,5]]:vocab[z[j,b[j,1]]] for j in where}
        if strict and dep>=8:assert len(table)==4 and records[0]['answer'] not in table
        rec['observed']=table
    save(out/'demo.json',dict(case=tag,inputs=records,donors=transplants,item=truth['items'][item],
                      colors=truth['colors'],vocab=vocab,lag=m.lag,names=truth['depots']))
    for r in records:
        print(r['prefix'],r['answer'],np.round(r['gate'],3),[v['top'] for v in r['modes'].values()])
    for r in transplants:print(r['prefix'],r['answer'],'on recipient',r['expected'])
    seal(out,dict(kind='frozen_example',world=61 if final else 31 if strict else 11))
if __name__=='__main__':
    import sys
    run('--strict' in sys.argv,'--final' in sys.argv)
