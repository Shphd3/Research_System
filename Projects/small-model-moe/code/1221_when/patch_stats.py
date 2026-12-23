from textdata import *
import csv,json
w=csv.writer(open(L/'patch.csv','w'))
w.writerow('model panel previous_pair docs targets contrast mean lo hi'.split())
repeat=counts(2,1)>0
for m in models:
    pa=[dict(np.load(O/f'patch_{m}_{d}.npz')) for d in domains]
    p={k:cat([a[k] for a in pa]) for k in pa[0]}
    orig=old(m)
    near=(p['left']+p['right'])/2
    scores={'reuse':orig['B']-orig['A'],'at':p['same']-p['native'],'near':near-p['native'],'diff':p['same']-near,
            'target_move':p['same_size'],'local_move':(p['left_size']+p['right_size'])/2}
    for d in ['all']+domains:
        for group in [0,1]:
            mask=p['valid']&(repeat==group)
            if d!='all':mask &= (docdom[:,None]==d)
            ix=mask.any(1)
            a=np.stack([(v*mask).sum(1) for v in scores.values()]+[mask.sum(1)],1)[ix]
            draw=np.random.default_rng(12128).multinomial(len(a),np.ones(len(a))/len(a),5000)@a
            means=a.sum(0)[:-1]/mask.sum()
            ci=np.quantile(draw[:,:-1]/draw[:,[-1]],[.025,.975],axis=0)
            for j,key in enumerate(scores):
                w.writerow([m,d,group,len(a),mask.sum(),key,means[j],*ci[:,j]])
    if m=='base':
        cases=[]
        for j,i in [(754,8),(903,1),(864,12)]:
            assert p['valid'][j,i]
            t=rows[j,129+i];q=p['pos'][j,i]
            assert rows[j,q]==t
            cases.append(dict(row=j,slot=i,source=int(q),token=decode(t),context=tok.decode(rows[j,119+i:129+i].tolist()),prev=tok.decode(rows[j,q-5:q+1].tolist()),
              prob={k:float(np.exp(-v[j,i])) for k,v in dict(A=orig['A'],B=orig['B'],same=p['same'],left=p['left'],right=p['right']).items()},
              hit=bool(repeat[j,i]),top_A=decode(orig['top_A'][j,i]),top_B=decode(orig['top_B'][j,i]),G=float(scores['reuse'][j,i])))
        (L/'examples.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
