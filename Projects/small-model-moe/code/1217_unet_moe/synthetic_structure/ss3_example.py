"""Recreate the SS3 development illustration from frozen prediction traces. No rerun."""
import argparse
import math
import shutil

import torch
from ss3_tasks import *


def build_example():
    torch.set_num_threads(1)
    d = ROOT/'ss_p9'
    run = read(d/'manifest.json')
    meta = read(d/'config.json')
    assert run['split']=='development' and meta['data']=='ss_d3'
    family,w = 36001,360010
    src = ROOT/'inputs/ss_d3'
    dataset = read(src/'manifest.json')
    record, = [r for r in dataset['records'] if r['w']==w]
    assert meta['digest']==sha(src/'manifest.json')
    world_file = src/f'w{w}.npz'
    assert sha(world_file)==record['sha']
    with np.load(world_file) as store:
        v = {k:store[k] for k in store.files}
    assert record['family']==family and record['lector']==82401
    reader_root = ROOT/'inputs/ss_reader'
    reader = read(reader_root/'manifest.json')
    assert sha(reader_root/'manifest.json')==meta['reader']
    foundation, = [a for a in reader['records'] if a['world']==record['lector']]
    assert sha(foundation['checkpoint'])==foundation['sha']
    W = torch.load(foundation['checkpoint'],map_location='cpu',weights_only=False)['model']['lm_head.weight'].float().numpy()
    cache = reader_root/'w82401.npz'
    assert sha(cache)==reader['files'][cache.name]
    with np.load(cache) as f:
        codes = {'pre':f['train'],'old':f['test']}
    books = PROJECT/'inputs/balanced82401'
    book_meta = read(books/'manifest.json')
    files = ['arrays.npz','truth.json','vocab.json']
    check_files(books,{k:book_meta['files'][k] for k in files})
    with np.load(books/'arrays.npz') as f:
        arrays = {'pre':f['pre_x'],'old':f['old_x']}
    vocab = read(books/'vocab.json')
    truth = read(books/'truth.json')
    aliases = {a:b for b,group in zip(truth['branches'],truth['aliases']) for a in group}
    def word(index):
        return vocab[55+int(index)]
    def doc(split,j,raw):
        a = arrays[split][j]
        assert int(a[43])==73
        branch = aliases[int(a[40])]
        match, = np.flatnonzero((a[2:33:8]==branch)&(a[4:33:8]==a[37]))
        assert a[7+8*match]==55+raw
        predicted = int((W@codes[split][j]).argmax())-55
        tokens = [vocab[t] for t in a]
        return dict(source_split=split+'_x',row=int(j),token_ids=a.tolist(),input_tokens=tokens,
                    raw_text=' '.join(tokens),alias=vocab[a[40]],branch=vocab[branch],item=vocab[a[37]],
                    selected_row=int(match),true_reader_answer=word(raw),reader_prediction=word(predicted),
                    raw=int(raw),predicted_raw=predicted)
    loaded = {}
    ck_files = {}
    for cell in CELLS:
        for mode in ('serial_cap','flat0','flat'):
            name = f'w{w}_{cell}_{mode}'
            key = name+'/final.pt'
            path = d/'train'/key
            expected = run['files']['train/'+key]
            assert sha(path)==expected
            ck = torch.load(path,map_location='cpu',weights_only=False)
            cfg = ck['config']
            assert cfg['w']==w and cfg['cell']==cell and cfg['mode']==mode
            assert cfg['seed']==100000+family and cfg['stream']==record['train']
            assert cfg['target']==record['targets'][cell] and ck['step']==448
            loaded[(cell,mode)] = ck['outputs']
            ck_files[name] = dict(file=str(path),sha256=expected,start=ck['start'])
    assert len({q['start'] for q in ck_files.values()})==1
    a,x = v['test_plan'],v['test_raw']
    truth_y = v['c1n1'][a,x]
    target = (a>=4)&v['target'][a-4]&~v['allowed'][a-4,x]&v['role_c1n1'][a,x].astype(bool)
    early = v['bases'][v['p'][a-4],x]
    trial = loaded['c1n1','serial_cap']['x16']
    eligible = target&(trial['pred']==truth_y)&(trial['coarse_pred']==early)
    idx = int(np.flatnonzero(eligible)[0])
    assert idx==8320 and int(target.sum())==192 and int(eligible.sum())==192
    focal,u = int(a[idx]),int(x[idx])
    h = focal-4
    p,g = int(v['p'][h]),int(v['g'][h])
    mid,final = int(early[idx]),int(truth_y[idx])
    assert (focal,u,p,g,mid,final)==(4,4,0,0,14,9)
    def prob(q,key):
        value = float(q[key])
        return min(1.,math.exp(-value))
    def trace(cell,mode,index):
        new = int(a[index])>=4
        y = int(v[cell][a[index],x[index]])
        z = int(early[index]) if new else y
        result = {}
        for step,key in GRID.items():
            t = loaded[cell,mode][key]
            q = {k:arr[index] for k,arr in t.items()}
            pick = int(q['pred'])
            item = dict(step=int(step),targets=step*BATCH,phase=key,answer=word(y),prediction=word(pick),
                        gold_probability=prob(q,'nll'),nll=float(q['nll']),
                        correct=pick==y,selected=q['choices'].tolist(),top_weight=float(q['confidence']))
            if 'coarse_pred' in q:
                item.update(coarse_gold=word(z),coarse_prediction=word(q['coarse_pred']),
                            coarse_nll=float(q['coarse_nll']),coarse_gold_probability=prob(q,'coarse_nll'),
                            hard_coarse_prediction=word(q['hard_coarse_pred']),
                            hard_coarse_gold_probability=prob(q,'hard_coarse_nll'))
            if 'soft_routes' in q:
                s = q['soft_routes'].astype('f4').reshape(2,4)
                item.update(first_route=s[0].tolist(),second_route=s[1].tolist(),
                            first_expert=int(s[0].argmax()),second_expert=4+int(s[1].argmax()),
                            direct_probability=float(q['direct']),hard_prediction=word(q['hard_pred']),
                            hard_gold_probability=prob(q,'hard_nll'),hard_nll=float(q['hard_nll']))
            result[key] = item
        return result
    def evidence(t,raw,role):
        which = np.flatnonzero((v['train_plan']==t)&(v['train_raw']==raw))
        rows = v['train_rows'][which]
        probe = int(np.flatnonzero((a==t)&(x==raw))[0])
        assert len(rows)>0 and not np.array_equal(arrays['pre'][rows[0]],arrays['old'][v['test_rows'][probe]])
        examples = doc('pre',int(rows[0]),raw)
        assert examples['reader_prediction']==examples['true_reader_answer']
        evidence = dict(role=role,plan_index=int(t),opaque_name=int(v['names'][t]),argument=word(raw),
                        first_exposure=examples,train_occurrences=len(which),
                        train_in_warmup=int((which<WARM*BATCH).sum()),
                        train_in_joint=int(((which>=WARM*BATCH)&(which<JOINT*BATCH)).sum()),
                        train_in_review=int((which>=JOINT*BATCH).sum()),
                        first_train_position=int(which[0]),first_update=1+int(which[0]//BATCH),
                        answer_by_cell={c:word(v[c][t,raw]) for c in CELLS},
                        independent_probe_index=probe,
                        independent_probe=doc('old',int(v['test_rows'][probe]),raw),
                        independent_predictions=trace('c1n1','serial_cap',probe))
        if t>=4:
            assert len(rows)==16
            evidence.update(intermediate=word(v['bases'][v['p'][t-4],raw]),
                            train_positions=which.tolist(),train_rows=rows.tolist(),
                            supplier_sibling={c:int(v['supplier'][int(c[1]),t-4]) for c in CELLS})
        return evidence
    providers = []
    same_group = []
    for donor in np.flatnonzero(v['g']==g):
        pred_id = v['p'][donor]
        j = int(np.flatnonzero(v['bases'][pred_id]==mid)[0])
        same_group.append(dict(opaque_name=int(v['names'][donor+4]),argument=word(j),
                               shown=bool(v['allowed'][donor,j]),parent=int(pred_id)))
        if v['allowed'][donor,j]:
            providers.append(evidence(donor+4,j,'other_name_same_modification'))
    assert len(providers)==2
    focus_count = int(((v['train_plan']==focal)&(v['train_raw']==u)).sum())
    assert focus_count==0
    body = dict(world=w,family=family,sibling=0,split='development',variant='synthetic_English_lookup',
                source=dict(benchmark='SS3/SS-P9',ledger=str(d/'manifest.json'),ledger_sha256=sha(d/'manifest.json'),
                            data=str(world_file),data_sha256=sha(world_file),
                            reader_checkpoint=foundation['checkpoint'],reader_sha256=foundation['sha'],
                            books=str(books),book_files={name:book_meta['files'][name] for name in files},
                            checkpoints=ck_files),
                selection=dict(method='First SS-D3 development world, first standard test index where a held modified focal alias '
                                      'was predicted correctly at x16 by serial_cap on both early and final words in c1n1. '
                                      'Other cells and baseline outcomes were read afterwards. Illustrative, not an independent estimate.',
                               candidate_rows=int(target.sum()),matching_rows=int(eligible.sum()),
                               distinct_argument_pairs=int(target.sum()//32),index=idx),
                definitions=dict(indexing='zero-based positions and expert ids. Update and exposure counts start at one.',
                    probabilities='exp(-stored float32 NLL) of the correct word. Rounded soft routing probabilities were saved in float16.',
                    coarse='Probabilities of the intermediate answer for a new name, final answer for an old name.',
                    serial='first_route covers experts 0..3. second_route covers experts 4..7. direct_probability is total bypass weight. '
                           'selected is the top-1 from each group for hard evaluation. The soft forward uses all experts.',
                    ordinary='For flat0 and flat, selected reports the two routed experts and top_weight the first gate weight.',
                    exposure='x1,x2,x4,x8,x16 count demonstrations of each seen name-argument rule. The focal combination stays unseen.',
                    text='Retail is the common, neutral reader prefix. Each opaque name is an additional trainable-branch input, not embedded into that prefix.',
                    provider_probe='The first training document shows what the model saw. The route trace comes from a different held-out document with the same name and argument.'),
                target=dict(index=idx,plan_index=focal,opaque_name=int(v['names'][focal]),document=doc('old',int(v['test_rows'][idx]),u),
                            train_occurrences=focus_count,seen_argument_count=int(v['allowed'][h].sum()),
                            parent_label=p,modification_label=g,argument=word(u),intermediate=word(mid),gold=word(final)),
                old=evidence(p,u,'old_parent'),providers=providers,all_same_function_names=same_group,
                controls={c:dict(shared=bool(int(c[1])),nested=bool(int(c[3])),old_answer=word(v[c][p,u]),
                                 target=word(v[c][focal,u]),by_model={m:trace(c,m,idx) for m in ('serial_cap','flat0','flat')}) for c in CELLS})
    return body


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    dst = ROOT/'analysis/p9_example'
    obj = build_example()
    if args.verify:
        assert read(dst/'example.json')==obj
        check_files(dst,read(dst/'manifest.json')['files'])
        print('exact replay of',dst/'example.json')
    else:
        dst.mkdir(parents=True)
        shutil.copyfile(HERE/'ss3_example.py',dst/'ss3_example.py')
        save(dst/'example.json',obj)
        seal(dst,dict(verified='per-checkpoint identity and trace decoding',world=obj['world']))

