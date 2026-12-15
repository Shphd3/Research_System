"""All uncertainty is conditional on the fitted basis. Resample document pairs within relations."""
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import argparse,sys,math,json,csv
from panel import OLD,OUT,SRC,HERE,MANIFEST,sha,dump
sys.path.insert(0,str(SRC))
from overlap_metrics import common_eigen
REL=sorted(MANIFEST['weight_counts'])
P=np.array([MANIFEST['weight_counts'][r] for r in REL],float)
P/=P.sum()
RANKS=(2,4,8,16,32)

def table(p,rows):
    assert rows
    with p.open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def read(p):return [json.loads(s) for s in p.read_text().splitlines()]

def behavior(out,raw):
    lookup={(r['kind'],r['line'],r['changed']):r for r in raw}
    facts=defaultdict(list)
    ret=[]
    for (kind,line,changed),base in lookup.items():
        if changed or kind=='text':continue
        alt=lookup[(kind,line,True)]
        agrees=alt['gap']<0 if kind=='qa' else alt['gap']>0
        rec={k:base[k] for k in ['kind','line','fact','order','stratum','split','group','selected','literal','both_literal','equal_span','subject','pop','answer','other','plain_answer','alt','query','gap','nll']}
        rec.update(new_gap=alt['gap'],same_query=alt['equal_query'],original=base['gap']>0,new_expected=agrees,
                   both=agrees and base['gap']>0,original_top=base['top']==base['expected_id'],cf_top=alt['top']==alt['expected_id'])
        facts[kind,base['fact']].append(rec);ret.append(rec)
    table(out/'paired.csv',ret)
    stat=[];passed=set()
    for (kind,fact),v in facts.items():
        assert sorted(t['order'] for t in v)==[0,1]
        if all(t['both'] for t in v):passed.add((kind,fact))
    for name in ['qa','copy']:
        for role in ['common_fit','common_eval','tail_fit','tail_eval','both_hot','both_cold']:
            for group in ['selected','all_candidates']:
                if group=='all_candidates' and (name!='qa' or role not in ['common_fit','common_eval','both_hot']): continue
                for filt in ['any','both_literal','matched','both']:
                    for rel in ['all']+REL:
                        base=[]
                        for (kind,uid),v in facts.items():
                            x=v[0]
                            if kind!=name or (rel!='all' and x['stratum']!=rel):continue
                            if group=='selected' and not x['selected']:continue
                            if x['split']!=role and not (role=='both_hot' and x['split'].startswith('common') or role=='both_cold' and x['split'].startswith('tail')):continue
                            if filt in ('both_literal','both') and not x['both_literal']:continue
                            if filt in ('matched','both') and not all(y['equal_span'] and y['same_query'] for y in v):continue
                            base.append(v)
                        if not base:continue
                        stat.append(dict(kind=name,role=role,selection=group,subset=filt,relation=rel,facts=len(base),document_pairs=len({v[0]['group'] for v in base}),
                          original_both_orders=sum(all(z['original'] for z in v) for v in base),
                          success_both_orders=sum(all(z['both'] for z in v) for v in base),
                          original_and_cf_top1_both_orders=sum(all(z['original_top'] and z['cf_top'] for z in v) for v in base),
                          success_orders=sum(sum(z['both'] for z in v) for v in base),orders=2*len(base)))
    table(out/'behavior.csv',stat)
    return passed

def bootmatrix(target):
    rng=np.random.default_rng(1214)
    B=2000
    # The two orders and both targets of the same pair move together.
    operators=[]
    for rel in REL:
        keys=sorted({r['group'] for r in target if r['stratum']==rel})
        assert len(keys)==10
        flags=np.array([[x['group']==key for x in target] for key in keys],float)
        assert np.all(flags.sum(1)==4)
        w=rng.multinomial(10,[.1]*10,size=B)
        operators.append(np.vstack((np.ones((1,10)),w))@flags/40)
    return np.stack(operators,axis=1)

def intervals(x):
    return [float(v) for v in np.quantile(x[1:],[.025,.975])]

def partition(rows,kind,role):
    return np.array([i for i,x in enumerate(rows) if x['kind']==kind and x['split']==role],int)

def analyze(model,layer,root,rows,passed,out):
    dest=out/f'L{layer}';dest.mkdir()
    check=json.loads((root/'checks.json').read_text())
    old=OLD/'models'/model/f'L{layer}'
    oldreport=json.loads((old/'kappa.json').read_text())
    gram=dict(np.load(root/'grams.npz'))
    assert set(gram)=={'Q','K','V'}
    t=partition(rows,'qa','tail_eval');target=[rows[k] for k in t]
    cuts={'hot_qa':partition(rows,'qa','common_fit'),'hot_copy':partition(rows,'copy','common_fit'),
          'wiki_text':partition(rows,'text','common_fit'),'cold_qa':partition(rows,'qa','tail_fit'),
          'cold_copy':partition(rows,'copy','tail_fit')}
    for ref in ('cold_qa','cold_copy'):
        cuts[ref+'_128']=np.concatenate([np.array([k for k in cuts[ref] if rows[k]['stratum']==r])[:32] for r in REL])
    for a,b in [('hot_qa','hot_copy'),('cold_qa','cold_copy')]:
        assert [(rows[i]['line'],rows[i]['target_id']) for i in cuts[a]]==[(rows[i]['line'],rows[i]['target_id']) for i in cuts[b]]
    targets=set(y['page'] for y in target)|set(y['otherpage'] for y in target)
    assert all(not ({rows[i]['page'],rows[i]['otherpage']}&targets) for I in cuts.values() for i in I)
    W=bootmatrix(target)
    def groups(mask):
        dist=np.array([[x['stratum']==r and mask(x) for x in target] for r in REL],float)
        return dist/np.maximum(dist.sum(1)[:,None],1)
    masks=dict(all=W[0],both_literal=groups(lambda x:x['both_literal']),
               paired_success=groups(lambda x:('qa',x['fact']) in passed),
               paired_and_literal=groups(lambda x:x['both_literal'] and ('qa',x['fact']) in passed))
    ex=np.array([i for i,x in enumerate(rows) if x['fact']=='4037342' and x['order']==0 and x['kind']=='qa'])[0]
    ex2=np.array([i for i,x in enumerate(rows) if x['fact']=='4037342' and x['order']==0 and x['kind']=='copy'])[0]
    results=[];signed=[];examples=[];details=[];contrasts=[];stability=[];validated={}
    for block in ['Q','K','V','QK','QKV']:
        G=sum(gram[b] for b in block);dim=sum(check['dims'][b] for b in block)
        T=G[np.ix_(t,t)]
        n2=np.einsum('bri,ij,brj->br',W,T,W,optimize=True)
        assert np.all(n2>0)
        denom=n2@P
        draws={}
        for label,I in cuts.items():
            C=G[np.ix_(I,I)]
            lam,U=common_eigen(C,len(I))
            assert len(lam)>=32
            coef=(U[:,:32]/np.sqrt(lam[:32])).T@G[I]
            assert np.isfinite(coef).all()
            coords=(W.reshape(-1,len(t))@coef[:,t].T).reshape(len(W),4,32)
            cum=np.cumsum(coords**2,axis=2)
            leverage=C.diagonal()/np.trace(C)
            for rank in RANKS:
                pr=cum[:,:,rank-1]
                z=(pr@P)/denom
                assert z.min()>=-1e-7 and z.max()<=1.00001
                draws[label,rank]=z
                lo,hi=intervals(z)
                rec=dict(block=block,reference=label,n_ref=len(I),rank=rank,coverage=lam[:rank].sum()/np.trace(C),
                  max_row_energy=leverage.max(),random_expectation=rank/dim,kappa=z[0],target_p025=lo,target_p975=hi,
                  projected_sq=pr[0]@P,full_sq=denom[0],**dict(zip(REL,pr[0]/n2[0])))
                results.append(rec)
                if block=='QKV' and label=='hot_qa':
                    historical=oldreport['tail']['eval']['ranks'][str(rank)]['kappa']
                    validated[rank]=dict(old=historical,new=z[0],diff=z[0]-historical)
            # Is the result driven by the norm of a few common rows? Row normalization is diagnostic.
            d=np.sqrt(np.maximum(C.diagonal(),1e-28))
            values,basis=common_eigen(C/d[:,None]/d[None,:],len(I))
            norm_coef=(basis[:,:8]/np.sqrt(values[:8])).T@(G[np.ix_(I,t)]/d[:,None])
            stability.append(dict(block=block,reference=label,raw=draws[label,8][0],
                normalized_common=(((W[0]@norm_coef.T)**2).sum(1)@P)/denom[0],
                effective_energy_rows=1/(leverage@leverage),max_fraction=leverage.max()))
            for name,M in masks.items():
                projection=((M@coef[:8,t].T)**2).sum(1)
                full=np.diag(M@T@M.T)
                for idx,r in enumerate(REL):
                    details.append(dict(block=block,reference=label,subset=name,relation=r,rows=np.count_nonzero(M[idx]),
                           kappa=projection[idx]/full[idx] if full[idx]>0 else '',projected_sq=projection[idx],full_sq=full[idx]))
                if np.all(full>0):
                    details.append(dict(block=block,reference=label,subset=name,relation='all',rows=np.count_nonzero(M),
                           kappa=(projection@P)/(full@P),projected_sq=projection@P,full_sq=full@P))
            for x in (ex,ex2):
                g2=G[x,x];part=float(coef[:8,x]@coef[:8,x])
                examples.append(dict(block=block,reference=label,kind=rows[x]['kind'],line=rows[x]['line'],fact=rows[x]['fact'],
                        original_sq=g2,projected_sq=part,kappa=part/g2,nll=rows[x]['nll'],target=rows[x]['plain_answer']))
        for rank in RANKS:
            for c1,c2 in [('hot_qa','hot_copy'),('hot_qa','wiki_text'),('hot_copy','wiki_text'),('cold_qa','cold_copy'),
                          ('hot_qa','cold_qa_128'),('hot_copy','cold_copy_128')]:
                diff=draws[c1,rank]-draws[c2,rank];lo,hi=intervals(diff)
                contrasts.append(dict(block=block,rank=rank,left=c1,right=c2,difference=diff[0],target_p025=lo,target_p975=hi))
        for label,I in list(cuts.items())[:5]+[(r,np.array([i for i in cuts['cold_qa'] if rows[i]['stratum']==r])) for r in REL]:
            src=G[np.ix_(I,t)]@W[0].T
            groups_i=sorted(set(rows[k]['group'] for k in I))
            doc=np.stack([src[[rows[k]['group']==h for k in I]].mean(0) for h in groups_i])
            for a,r in enumerate(REL):
                z=doc[:,a]/math.sqrt(n2[0,a])
                cross=src[:,a].mean();s_norm=math.sqrt(max(0,G[np.ix_(I,I)].mean()))
                signed.append(dict(block=block,source=label,target=r,n_sources=len(I),n_pairs=len(groups_i),
                    source_mean_norm=s_norm,eval_mean_norm=math.sqrt(n2[0,a]),mean_inner_product=cross,
                    cosine=cross/(math.sqrt(n2[0,a])*s_norm),relative_effect=cross/n2[0,a],
                    mean_projection=z.mean(),pair_sd=z.std(ddof=1),pair_variance=z.var(ddof=1)))
    for name,data in [('overlap',results),('sensitivity',stability),('contrasts',contrasts),('transfer',signed),
                      ('examples',examples),('subsets',details)]:table(dest/(name+'.csv'),data)
    dump(dest/'replication.json',validated)
    print(model,layer,'replication',validated[8],flush=True)
    assert check['pass'] and max(abs(v['diff']) for v in validated.values())<=.001
    for r in results:
        if r['rank']==8 and r['reference'] in list(cuts)[:5]:
            print(r['block'],r['reference'],round(r['kappa'],5),round(r['coverage'],4),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model');parser.add_argument('--run',default='run1');parser.add_argument('--dest',default='results')
    args=parser.parse_args();model=args.model
    root=OUT/args.run/model;out=OUT/args.dest/model
    receipt=json.loads((root/'receipt.json').read_text())
    assert all(sha(root/p)==s for p,s in receipt['hashes'].items())
    rows=read(root/'rows.jsonl'); tests=read(root/'probes.jsonl')
    out.mkdir(parents=True,exist_ok=False)
    passed=behavior(out,rows+tests)
    for layer in json.loads((root/'setup.json').read_text())['spec']['layers']:
        analyze(model,layer,root/f'L{layer}',rows,passed,out)
    dump(out/'analysis.json',{'program':sha(Path(__file__)),'run':args.run,'relations':REL,'weights':P.tolist(),
          'bootstrap':2000,'seed':1214,'checksums':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
if __name__=='__main__':main()
