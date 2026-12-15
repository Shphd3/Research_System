"""Read C500 with the C0 dictionary and C0 group centers, with identical held-out rows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import pairwise_distances_argmin
from threadpoolctl import threadpool_limits

from reasoning_clusters import Dictionary, features, select_examples, sparse_features, summarize
from reasoning_probes import OUT, TOKENIZER, Tokenizer, save_table, start_model


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(checkpoint):
    torch.set_num_threads(2)
    reference = OUT / 'C0' / 'clusters'
    destination = OUT / 'C500' / 'clusters'
    dictionary = Dictionary(1024)
    state = torch.load(reference / 'sae.pt', map_location='cpu', weights_only=True)
    dictionary.load_state_dict(state)
    trained_state = torch.load(destination / 'sae.pt', map_location='cpu', weights_only=True)
    if state.keys() != trained_state.keys() or not all(torch.equal(value, trained_state[key]) for key,value in state.items()):
        raise ValueError('C500 feature coordinates use different dictionary weights or normalization')
    ids = np.load(reference / 'figure_coordinate_ids.npy')
    np.testing.assert_array_equal(ids,np.load(destination / 'figure_coordinate_ids.npy'))
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    train, examples, triplets = select_examples()
    vocab = {v:i for i,v in enumerate(sorted({s for row in train for s in tokenizer.encode(row['prompt'],add_special_tokens=False).ids}))}
    model = start_model('C',checkpoint)
    dictionary.to(model.device)
    test = features(model,tokenizer,examples,False,vocab)
    reworded = features(model,tokenizer,examples,True,vocab)
    for panel in (test,reworded):
        panel['sparse'],_ = sparse_features(dictionary,panel['tail'],model.device)
    rows = []
    for name in ('tail','front','whole','sparse'):
        center_file = reference / f'{name}_centers.npy'
        centers = np.load(center_file)
        initial = np.load(reference / f'{name}_assignments.npz')
        np.testing.assert_array_equal(initial['base_ids'],[item['id'] for item in examples])
        np.testing.assert_array_equal(initial['triplets'],triplets)
        with threadpool_limits(limits=2):
            regular = pairwise_distances_argmin(test[name],centers)
            changed = pairwise_distances_argmin(reworded[name],centers)
        metrics = summarize(regular,changed,triplets,None)
        counts = np.bincount(changed,minlength=4)
        rows.append(dict(view=name,**metrics,unchanged_base_fraction=float(np.mean(regular==initial['base'])),
                         unchanged_alternate_fraction=float(np.mean(changed==initial['changed'])),
                         alternate_group_sizes=json.dumps(counts.tolist()),original_centers_sha256=digest(center_file)))
    save_table(destination/'frozen_centers.csv',rows)
    evidence = dict(layer_zero_based=13,read_point='post shared output projection, tail branch, final prefix token',
                    checkpoint_sha256=digest(checkpoint),reference_dictionary_sha256=digest(reference/'sae.pt'),
                    same_dictionary_tensors=True,same_feature_ids=True,figure_feature_ids=ids.tolist(),
                    same_test_ids_and_triplets=True,test_rows=len(examples),triplets=len(triplets))
    (destination/'coordinate_check.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(rows,ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    run(p.parse_args().checkpoint)
