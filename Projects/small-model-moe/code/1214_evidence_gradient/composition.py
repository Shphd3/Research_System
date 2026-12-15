"""How aggregation and answer vocabulary affect the fixed reference contrast, after main analysis."""
from analyze import partition,REL,P,table,read
from panel import OUT,sha,dump
import numpy as np
import json,csv
from pathlib import Path

def run(model):
    root=OUT/'run1'/model;dst=OUT/'audit'/model
    rows=read(root/'rows.jsonl')
    held=partition(rows,'qa','tail_eval')
    ref=partition(rows,'qa','common_fit');ids=set(rows[i]['target_id'] for i in ref)
    views=[]
    for layer in json.loads((root/'setup.json').read_text())['spec']['layers']:
        source=dict(np.load(root/f'L{layer}'/'grams.npz'))
        check={(z['block'],z['reference']):z for z in csv.DictReader(open(OUT/'results'/model/f'L{layer}/overlap.csv')) if z['rank']=='8'}
        for block in ['Q','K','V','QK','QKV']:
            G=sum(source[x] for x in block)
            for refname,idx in [('hot_qa',ref),('hot_copy',partition(rows,'copy','common_fit')),('wiki_text',partition(rows,'text','common_fit'))]:
                eig,basis=np.linalg.eigh(G[np.ix_(idx,idx)])
                projected=((G[:,idx]@basis[:,-8:])/np.sqrt(eig[-8:]))
                total=[];ener=[];submetrics=[]
                for rel in REL:
                    cells=np.array([i for i in held if rows[i]['stratum']==rel])
                    a=G[np.ix_(cells,cells)]
                    norms=a.diagonal()
                    pr=projected[cells]
                    n2=float(a.mean());p2=float((pr.mean(axis=0)**2).sum())
                    assert abs(p2/n2-float(check[block,refname][rel]))<1e-7
                    total.append(n2);ener.append(p2)
                    perrow=(pr**2).sum(1)/norms
                    nondup=np.array([i for i in cells if rows[i]['target_id'] not in ids])
                    unique_n=float(G[np.ix_(nondup,nondup)].mean())
                    unique_p=float((projected[nondup].mean(axis=0)**2).sum())
                    submetrics.append(dict(basic_n=len(cells),n_disjoint=len(nondup),
                                 disjoint_den=unique_n,disjoint_num=unique_p,disjoint_kappa=unique_p/unique_n,
                                 individual_average=float(perrow.mean()),nll=np.mean([rows[i]['nll'] for i in cells])))
                total=np.array(total);ener=np.array(ener)
                assert np.isclose(P@ener/(P@total),float(check[block,refname]['kappa']))
                for i,rel in enumerate(REL):
                    keep=np.arange(4)!=i
                    views.append(dict(model=model,layer=layer,block=block,reference=refname,relation=rel,prior_weight=P[i],
                             mean_grad_sq=total[i],projected_sq=ener[i],denominator_share=P[i]*total[i]/(P@total),
                             kappa=ener[i]/total[i],overall=P@ener/(P@total),
                             exclude_this_relation=(P[keep]@ener[keep])/(P[keep]@total[keep]),
                             macro=np.mean(ener/total),**submetrics[i]))
    table(dst/'composition.csv',views)
    for v in views:
        if v['block']=='QKV' and v['reference']!='wiki_text' and v['relation']=='genre':
            print(v['model'],v['layer'],v['reference'],{k:round(v[k],5) for k in ['kappa','overall','denominator_share','exclude_this_relation','macro','disjoint_kappa']})
if __name__=='__main__':
    run('qwen06');run('qwen8')
