"""Sub-quantization readout and published natural-example verification."""
from data import *
from frozen import Replay,torch
from natural import triples
@torch.inference_mode()
def run(m):
    rows=[]
    model=Replay(m)
    for corpus in ('proof','natural'):
        for c in content(OUT/(corpus+'_panel.jsonl')):
            ids=torch.tensor([model.encode(c[k]).ids for k in ('orig','flip_premise','irrelevant_ctrl')],device='cuda')
            hid=model.decoder(input_ids=ids,use_cache=False).last_hidden_state[:,-1].float()
            opts=model.model.lm_head.weight[c['audit'][m]['answer_ids']].float()
            vals=(hid@(opts[c['gold']]-opts[1-c['gold']])).tolist()
            rows.append(dict(id=c['id'],corpus=corpus,model=m,family=c['family'],orig=vals[0],flip=vals[1],ctrl=vals[2],sensitivity=abs(vals[0]-vals[1])-abs(vals[0]-vals[2])))
    save_csv(OUT/f'fp32_readout_{m}.csv',rows)
def validate():
    paths=list((ROOT/'round1_openthoughts/source').glob('*11-of*'));lookup={r['source_row']:r for r in content(OUT/'natural_panel.jsonl')}
    out=[];idx=-1
    for batch in pq.ParquetFile(paths[0]).iter_batches(batch_size=64):
        for rec in batch.to_pylist():
            idx+=1
            if idx not in lookup:continue
            r=lookup[idx]
            val=next(t for t in triples(rec) if t[:3]==(r['instance'],r['flip_instance'],r['ctrl_instance']))
            assert list(val[-3:])==r['oracle'] and r['source_reasoning'].split()==rec['deepseek_reasoning'].strip().split()[:len(r['source_reasoning'].split())]
            out.append(dict(id=r['id'],row=idx,original=val[0],flipped=val[1],control=val[2],published_gold=val[5],published_flip=val[6],published_control=val[7],reasoning_verified=True))
    assert len(out)==30;save_csv(OUT/'published_natural_oracles.csv',out)
if __name__=='__main__':
    validate() if sys.argv[1]=='validate' else run(sys.argv[1])
