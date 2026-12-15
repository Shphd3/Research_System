"""Evaluate evidence dependence of a completed expert run on held-out table edits."""
from pathlib import Path
import numpy as np
import torch
from experts_train import Bank, SAE_FILE, cli, dump, evaluate, model_for, npz, prefix


def run(args):
    if args.hint or args.uniform_mapping:
        raise ValueError('Paired main-data edits are defined for the no-hint, family-specific task')
    folder=args.out/f"{args.group}_s{args.seed}"
    state=torch.load(folder/'latest.pt',map_location=args.device,weights_only=False)
    config=state['config_key']
    args.base_checkpoint=None if config['base']=='C step zero' else Path(config['base'])
    model=model_for(args)
    bank=Bank(args.group,args.seed).to(args.device)
    bank.load_state_dict(state['bank'])
    orig=npz(folder/'test_predictions.npz')
    best=orig['choices'][orig['candidate_logits'].argmax(1)]
    score_orig=best==orig['labels']
    differences={}
    for edit in ('flip','ctrl'):
        data=npz(args.data/f'test_{edit}.npz')
        assert np.array_equal(data['base_id'],orig['base_id'])
        routes=orig['routes'].copy()
        if args.group in ('feature','sae_feature'):
            kind='sae' if args.group=='sae_feature' else 'plain'
            centers=torch.tensor(np.load(args.out/'routers'/kind/'centers.npy'),device=args.device)
            dictionary=None
            if kind=='sae':
                from reasoning_clusters import Dictionary
                dictionary=Dictionary(1024).to(args.device)
                dictionary.load_state_dict(torch.load(SAE_FILE,map_location=args.device,weights_only=True))
                dictionary.requires_grad_(False).eval()
            for off in range(0,len(routes),args.eval_batch):
                ix=np.arange(off,min(len(routes),off+args.eval_batch))
                ids,lens=prefix(data,ix,args.device)
                vec=model.features(ids,lens)['tail_write'].float()
                if dictionary is not None:vec=dictionary.code(vec)
                routes[ix]=torch.cdist(vec,centers).argmin(1).cpu().numpy()
        path=folder/f'test_{edit}_predictions.npz'
        evaluate(model,bank,data,routes,args,path)
        pred=npz(path)
        picked=pred['choices'][pred['candidate_logits'].argmax(1)]
        score=picked==data['labels']
        assert np.all(orig['labels']!=data['labels']) if edit=='flip' else np.all(orig['labels']==data['labels'])
        rows=[]
        for level in (1,3,8,16):
            section=data['freq']==level
            for region,dist in [('all',np.ones(len(routes),bool)),('distance_le_24',data['distance']<=24),('distance_gt_24',data['distance']>24)]:
                mask=section&dist
                if not mask.any():continue
                correct_orig=int((mask&score_orig).sum())
                rows.append(dict(freq=level,distance=region,examples=int(mask.sum()),original_correct=correct_orig,
                                 change_prediction=float((picked[mask]!=best[mask]).mean()),
                                 same_route=float((routes[mask]==orig['routes'][mask]).mean()),
                                 both_correct=float((score_orig[mask]&score[mask]).mean()),
                                 edited_correct_given_orig=float((mask&score_orig&score).sum()/correct_orig) if correct_orig else None))
        differences[edit]=rows
    dump(folder/'edits.json',dict(step=state['step'],edits=differences,
                                  random_load_route='fixed by original base instance'))


if __name__=='__main__':
    run(cli().parse_args())
