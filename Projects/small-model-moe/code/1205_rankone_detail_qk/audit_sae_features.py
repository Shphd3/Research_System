"""Read the checkpoint's own Q-residual SAE, expert loads, and activating text."""
import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from audit_k_common import load_checkpoint, sha
from paired_readout import load_eval

LAYERS = (2, 3, 4, 5)
EXPERTS = 4
CONTEXT = 2048


def decompose(router, query):
    values, indices = router.encoder(query.detach()).relu().topk(router.top, dim=-1)
    groups = indices // router.features_per_group
    scores = values.float().new_zeros((*values.shape[:-1], len(router.experts)))
    scores.scatter_add_(-1, groups, values.float().square())
    return values, indices, scores


@contextmanager
def observe(model):
    captures = {}
    saved = {}
    for layer in LAYERS:
        router = model.layers[layer].self_attn.q_side
        saved[layer] = router.forward

        def forward(x, residual, valid=None, layer=layer, router=router, original=router.forward):
            delta, gate, route, aux = original(x, residual, valid)
            values, indices, scores = decompose(router, residual)
            probabilities = scores.softmax(-1)
            observed_gate, observed_route = probabilities.max(-1)
            torch.testing.assert_close(observed_gate, gate, rtol=0, atol=0)
            assert torch.equal(observed_route, route)
            captures[layer] = (x, residual, delta, values, indices, scores, gate, route)
            return delta, gate, route, aux

        router.forward = forward
    try:
        yield captures
    finally:
        for layer, original in saved.items():
            model.layers[layer].self_attn.q_side.forward = original


def evaluation_counts(sparse, bins, indices):
    feature = sparse["indices"][indices].long().numpy()
    active = sparse["values"][indices].float().numpy() > 0
    return ((bins[feature] == 0) & active).sum(-1)


def token_association(fit, test):
    seen = fit.sum(-1) >= 32
    prediction = fit.argmax(-1)
    support = test[seen].sum()
    chance = test[seen, fit.sum(0).argmax()].sum()
    return dict(coverage=float(support/test.sum()), accuracy=float(test[seen, prediction[seen]].sum()/support),
                fit_majority_accuracy=float(chance/support), known_token_types=int(seen.sum()))


def rows_csv(file, rows):
    with file.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def context_text(tokenizer, raw, sequence, position):
    begin = sequence * CONTEXT + position
    left = max(sequence * CONTEXT, begin-12)
    right = min((sequence+1) * CONTEXT, begin+7)
    def decode(tokens):
        return tokenizer.decode([int(v) for v in tokens], skip_special_tokens=False)
    return decode(raw[left:begin]), decode(raw[begin:begin+1]), decode(raw[begin+1:right])


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    model, cfg, _, digest = load_checkpoint(args.config, args.checkpoint, args.out)
    raw, sparse, bins = load_eval(cfg)
    reference_counts = np.load(args.reference)["counts"][:, 1]
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    width = model.layers[LAYERS[0]].self_attn.q_side.encoder.out_features
    vocab = model.output_weight.shape[0]
    assert all(model.layers[i].self_attn.q_side.encoder.out_features == width for i in LAYERS)
    fit_ids = set(np.random.default_rng(81).choice(1024, size=512, replace=False))
    n = args.sequences
    route_counts = np.zeros((len(LAYERS), 6, EXPERTS), dtype=np.float64)
    token_counts = np.zeros((len(LAYERS), 2, vocab, EXPERTS), dtype=np.int64)
    occurrence = torch.zeros((len(LAYERS), width), dtype=torch.long, device="cuda")
    support_wins = torch.zeros_like(occurrence)
    won_energy = torch.zeros_like(occurrence, dtype=torch.float64)
    score_stats = np.zeros((len(LAYERS), 11))
    maxima = np.zeros((len(LAYERS), n, width), dtype=np.float16)
    locations = np.full((len(LAYERS), n, width), CONTEXT, dtype=np.int16)
    dictionaries = {i: F.normalize(model.layers[i].self_attn.q_side.decoder.weight.float(), dim=0) for i in LAYERS}

    with observe(model) as captured:
        for start in range(0, n, 2):
            offsets = np.arange(start*CONTEXT, (start+2)*CONTEXT).reshape(2, CONTEXT)
            text = raw[offsets]
            tail = evaluation_counts(sparse, bins, offsets)
            np.testing.assert_array_equal(tail.sum(1), reference_counts[start:start+2])
            x = torch.as_tensor(text, device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                model.forward_features(x)
                for i, layer in enumerate(LAYERS):
                    _, q, _, values, fi, scores, gate, route = captured[layer]
                    one = F.one_hot(route, EXPERTS)
                    active = values > 0
                    wins = fi // (width // EXPERTS) == route.unsqueeze(-1)
                    occurrence[i].scatter_add_(0, fi.flatten(), active.long().flatten())
                    support_wins[i].scatter_add_(0, fi.flatten(), (active & wins).long().flatten())
                    won_energy[i].scatter_add_(0, fi.flatten(), (values.double().square()*wins).flatten())
                    z = values.new_zeros((*values.shape[:-1], width)).scatter_(-1, fi, values)
                    q_hat = F.linear(z, dictionaries[layer])
                    error = (q_hat.float()-q.float()).square().sum(-1)
                    energy = q.float().square().sum(-1).clamp_min(1e-6)
                    winner_features = values.float().square().masked_fill(~wins, 0.)
                    biggest = winner_features.max(-1).values
                    margin = scores.topk(2, dim=-1).values.diff().neg().squeeze(-1)
                    without_top = scores.scatter_add(-1, route[..., None], -biggest[..., None])
                    soft_gate_half = (.25 * scores).softmax(-1).amax(-1)
                    soft_gate_double = (4. * scores).softmax(-1).amax(-1)
                    score_stats[i] += torch.stack((error.sum(), energy.sum(), (error/energy).sum(),
                        active.sum(), gate.sum(), soft_gate_half.sum(), soft_gate_double.sum(), margin.sum(),
                        (without_top.argmax(-1)!=route).sum(), (biggest/scores.max(-1).values.clamp_min(1e-8)).sum(),
                        (scores.argmax(-1) != (4.*scores).argmax(-1)).sum())).double().cpu().numpy()
                    route_np = route.cpu().numpy()
                    one_np = one.cpu().numpy()
                    route_counts[i,0] += one_np.sum(axis=(0,1))
                    route_counts[i,1] += np.einsum("bt,bte->e", tail, one_np)
                    route_counts[i,2] += np.einsum("bt,bte->e", gate.cpu().numpy(), one_np)
                    route_counts[i,3] += np.einsum("bt,bte->e", margin.cpu().numpy(), one_np)
                    route_counts[i,4] += np.einsum("bt,bte->e", (without_top.argmax(-1)!=route).cpu().numpy(), one_np)
                    route_counts[i,5] += np.einsum("bt,bte->e", (tail>0), one_np)
                    for side in range(2):
                        partition = int(start+side not in fit_ids)
                        token_counts[i, partition] += np.bincount((EXPERTS*text[side]+route_np[side]),
                            minlength=vocab*EXPERTS).reshape(vocab, EXPERTS)
                    index = fi.reshape(2, -1)
                    value = values.reshape(2, -1).float()
                    if args.winning_examples:
                        value = value.masked_fill(~wins.reshape(2,-1),0.)
                    peak = value.new_zeros((2,width)).scatter_reduce_(1,index,value,reduce="amax")
                    where = torch.arange(CONTEXT,device="cuda")[:,None].expand(CONTEXT,fi.shape[-1]).flatten()
                    where = torch.where((value==peak.gather(1,index)) & (value>0), where, CONTEXT)
                    pos = fi.new_full((2,width),CONTEXT).scatter_reduce_(1,index,where,reduce="amin")
                    maxima[i,start:start+2] = peak.half().cpu().numpy()
                    locations[i,start:start+2] = pos.short().cpu().numpy()
            if (start+2)%128==0 or start==0:
                print(f"SAE readout {start+2}/{n}", flush=True)

    features = occurrence.cpu().numpy()
    energy = won_energy.cpu().numpy()
    won = support_wins.cpu().numpy()
    n_tokens = n*CONTEXT
    results = {}
    examples = []
    expert_rows = []
    for i, layer in enumerate(LAYERS):
        n_loss, tot_energy, per_token_error, count, gate, gate_half, gate_double, gap, switches, top_share, scale_flip = score_stats[i]
        assert scale_flip == 0
        results[layer] = dict(features=width, l0=count/n_tokens, active_features=int((features[i]>0).sum()),
            reconstruction_energy_capture=1-n_loss/tot_energy, training_style_reconstruction_error=per_token_error/n_tokens,
            mean_gate=gate/n_tokens, gate_if_z_halved=gate_half/n_tokens, gate_if_z_doubled=gate_double/n_tokens,
            mean_energy_gap=gap/n_tokens, top_feature_drop_reroute=switches/n_tokens, mean_top_share=top_share/n_tokens,
            token_identity_predicts_router=token_association(*token_counts[i]))
        for j in range(EXPERTS):
            buckets = np.arange(j*(width//EXPERTS),(j+1)*(width//EXPERTS))
            likely = buckets[np.argsort(energy[i,buckets])[-4:][::-1]]
            load, tail_load, gate_sum, margin_sum, reroutes, tail_positions = route_counts[i,:,j]
            expert_rows.append(dict(layer=layer, expert=j, tokens=int(load), percent=100*load/n_tokens,
                tail_occurrences=int(tail_load), tail_percent=100*tail_load/route_counts[i,1].sum(),
                tail_positions=int(tail_positions), mean_gate=gate_sum/load, mean_energy_margin=margin_sum/load,
                reroute_after_top_feature_drop=reroutes/load, main_features=" ".join(map(str,likely)),
                top4_winning_score_fraction=float(energy[i,likely].sum()/energy[i,buckets].sum())))
            for f in likely:
                best = np.argsort(maxima[i,:,f],kind="stable")[-24:][::-1]
                words = [context_text(tokenizer,raw,k,int(locations[i,k,f])) for k in best if maxima[i,k,f]>0]
                main_word = max(set(w[1] for w in words),key=lambda w: (sum(x[1]==w for x in words),w))
                for rank, k in enumerate(best[:6]):
                    pos = int(locations[i,k,f])
                    if pos>=CONTEXT:
                        continue
                    prefix, token, suffix = context_text(tokenizer,raw,k,pos)
                    examples.append(dict(layer=layer, expert=j, feature=int(f), feature_active_tokens=int(features[i,f]),
                        feature_occurs_when_its_expert_wins=int(won[i,f]), rank=rank+1, score=float(maxima[i,k,f]),
                        dominant_word=main_word, dominant_word_top24_count=sum(w[1]==main_word for w in words),
                        sequence=int(k), position=pos, prefix=prefix, token=token, suffix=suffix))
    if args.winning_examples:
        rows_csv(args.out/"routed_feature_examples.csv",examples)
        return
    rows_csv(args.out/"experts.csv",expert_rows)
    rows_csv(args.out/"feature_examples.csv",examples)
    np.savez_compressed(args.out/"feature_counts.npz",active=features,active_when_selected=won,
                        winning_energy=energy,seq_peak=maxima,seq_peak_position=locations)
    result=dict(status="PASS",checkpoint_sha256=digest,eval_sha256=sha(cfg["evaluation"]["token_file"]),
        tokenizer_sha256=sha(args.tokenizer),tokens=n_tokens,tail_occurrences=int(route_counts[0,1].sum()),
        layers=results,fit_seq=512,expert_rows=expert_rows)
    (args.out/"features.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("config","checkpoint","out","reference","tokenizer"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--sequences",type=int,default=1024)
    parser.add_argument("--winning-examples",action="store_true")
    options = parser.parse_args()
    if options.sequences % 2 or not 4 <= options.sequences <= 1024:
        parser.error("--sequences must be even and between 4 and 1024")
    run(options)
