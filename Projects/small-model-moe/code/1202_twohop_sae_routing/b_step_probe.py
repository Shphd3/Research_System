"""Sequence forecasting at actual table/query step boundaries; reuse trained SAE only."""
import json,sys
import numpy as np,pandas as pd,torch
from b_synthetic import SAE,collect,fit_probe
from b_panels import B
from a_data import Dataset,OUT
from a_model import LookupModel
def main(seed,dual=False):
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
    folder=B/((f'dualactual_seed{seed}') if dual else f'lookup_seed{seed}'); dest=folder/'step_level';dest.mkdir(exist_ok=True)
    if dual:
        from a_dual import load_true_tail_probe
        model=load_true_tail_probe(seed)
    else:model=LookupModel.from_checkpoint(OUT/f'explicit_{seed}/adapter.pt')
    panels={};inds=[5,12,19,26,31,33,34,36]
    for s,n in [('train',512),('test',256)]:
        sel=np.random.default_rng(120207).choice(len(Dataset(s)),n,replace=False)
        y,_,ids,combo,evidence=collect(model,model,s,sel,seed,True,'trained',dual)
        assert ids.shape[1]==37
        codes={}
        for l in (13,15):
            pack=torch.load(folder/f'fresh_SAE_L{l}.pt',weights_only=True);sae=SAE().cuda();sae.load_state_dict(pack['state'])
            with torch.no_grad():
                x=torch.tensor(y[l][:,np.asarray(inds)-1],device='cuda',dtype=torch.float)
                codes[l]=sae((x-pack['mean'].cuda())/pack['rms'].cuda())[0].detach()
        panels[s]=codes
    keys=[f'test-{i:05}' for i in sel];scores=[];cases=[]
    for l in (13,15):
        losses,examples=fit_probe(panels['train'][l],panels['test'][l],combo,seed,dest,l,keys,evidence,ids[:,[0]+inds])
        for c in examples:
            c['actual_token_positions']=inds
            c['intervals']=['Table 1','Table 2','Table 3','Table 4','Query','Hop 1 query','Generated first hop','Hop 2 query']
            for e in c['edges']:e['source_token_position']=inds[e['source_pos']-1]
        cases+=examples
        for j,k in enumerate(keys):scores.append(dict(seed=seed,case=k,combo=int(combo[j]),layer=l,history_mse=float(losses['all_past'][j]),lag1_mse=float(losses['most_recent_only'][j])))
    pd.DataFrame(scores).to_csv(dest/'forecast.csv',index=False);(dest/'map_cases.json').write_text(json.dumps(cases))
if __name__=='__main__':main(int(sys.argv[1]),'--dual' in sys.argv)
