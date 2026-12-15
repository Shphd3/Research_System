from data import *
from build_proofwriter import render,stable_key
def main():
    path=ROOT/'round1_data/proofwriter/source/owa-test.parquet'
    base=content(ROOT/'round1_data/proofwriter/panel.jsonl');seen={r['source']['theory_id'] for r in base}
    toks=encode_all();rows=[];counts=Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        for source in batch.to_pylist():
            dep=source['depth']
            if dep not in (2,3,5) or counts[dep]>=110 or source['id'] in seen:continue
            # Deterministic thinning across the full published row order.
            if int(stable_key('r3-extend',source['id'])[:4],16)%3:continue
            for q in sorted(source['questions'],key=lambda r:stable_key('r3-q',r['id'])):
                if q['answer']!='True' or q['qdep']!=dep:continue
                try:doc=render(source,q,q['proof_graph'][0],0)
                except (ValueError,IndexError):continue
                added=list(make_rows(doc,source,toks))
                if not added:continue
                for r in added:r['source_split']='extension'
                rows.extend(added);counts[dep]+=1;break
    save_jsonl(OUT/'extra_candidates.jsonl',rows)
    print(counts,len(rows))
if __name__=='__main__':main()
