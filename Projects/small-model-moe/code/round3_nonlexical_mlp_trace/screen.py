import sys
from data import OUT,content
from frozen import Replay,append,torch
@torch.inference_mode()
def main():
    name,source=sys.argv[1:3]
    model=Replay(name)
    rows=content(OUT/(source+'_candidates.jsonl'))
    dest=OUT/(source+'_screen_'+name+'.jsonl')
    seen={s['id'] for s in content(dest)} if dest.exists() else set()
    with dest.open('a') as f:
        for row in rows:
            if row['id'] in seen: continue
            ids=torch.tensor([model.encode(row[k]).ids for k in ('orig','flip_premise','irrelevant_ctrl')],device='cuda')
            hidden=model.decoder(input_ids=ids,use_cache=False).last_hidden_state[:,-1]
            pair=model.model.lm_head(hidden).float()[:,row['audit'][name]['answer_ids']]
            gold=row['gold']
            scores=(pair[:,gold]-pair[:,1-gold]).tolist()
            append(f,dict(id=row['id'],scores=scores))
if __name__=='__main__': main()
