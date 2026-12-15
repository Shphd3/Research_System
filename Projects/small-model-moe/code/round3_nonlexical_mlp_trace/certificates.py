from data import *
from build_proofwriter import render
def verify():
    cases=content(OUT/'proof_panel.jsonl')
    lookup={r['doc'].split('/')[0]:r for r in cases}
    path=ROOT/'round1_data/proofwriter/source/owa-test.parquet'
    out=[];toks=encode_all()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for rec in batch.to_pylist():
            if rec['id'] not in lookup:continue
            r=lookup[rec['id']];qid=r['doc'].split('/')[1]
            q=next(q for q in rec['questions'] if q['id']==qid)
            for i,g in enumerate(q['proof_graph']):
                try:d=render(rec,q,g,i)
                except ValueError:continue
                found=next((z for z in make_rows(d,rec,toks) if z['id']==r['id'] and all(z[k]==r[k] for k in ('orig','flip_premise','irrelevant_ctrl','options','oracle'))),None)
                if not found:continue
                apps,_=proof_applications(g['tree']);rids={k for k,_ in apps.values()};fids={x for _,xs in apps.values() for x in xs if x.startswith('triple')}
                out.append(dict(id=r['id'],published_theory=rec['id'],published_query=qid,graph_index=i,depth=r['depth'],source_fact_text=[f['text'] for f in rec['facts'] if f['id'] in fids],source_rule_text=[f['text'] for f in rec['rules'] if f['id'] in rids],conclusion=d['steps'][d['gold_root_step']]['text'],intermediate_text=[t['text'] for t in g['intermediates']],oracle=found['oracle']))
                break
    if len(out)!=60:raise ValueError(len(out))
    save_jsonl(OUT/'proof_certificates.jsonl',out)
if __name__=='__main__':verify()
