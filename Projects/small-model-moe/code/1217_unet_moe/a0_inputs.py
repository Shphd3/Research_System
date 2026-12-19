"""Freeze the training identities, verified historical batches and held-out targets of A0."""
from universal import *
import csv
from registry import register
OLD=ROOT.parent/'20261031_dense_order_aligned_moe_baseline'
RUN=OLD/'runs/formal'
TOKENS=(500_000_000,1_000_000_000)
MEANS=(4.112929881883417,3.7794263552053637)
BASE=ROOT/'inputs/a0'
INPUTS=['dclm_pair_v1','tokenizer_qwen3_0p6b_base','checkpoint_moe_baseline_dense_aligned_initial_20261030',
        'dataset_teacher_routing_dev_eval_20261109']

def pack():
    cfg=read(RUN/'resolved_config.json')
    assert cfg['parameters']['total']==507988992 and cfg['config']['seed']==17
    identity=read(OLD/'inputs/initial_identity.json')
    assert sha(Path(identity['path']))==identity['sha256']=='02e8ca8bd6984b223d97ab4eb09e34a009c4047239b078bcd1cacc3f2580169c'
    assert cfg['initial_identity']['sha256']==identity['sha256']
    expected=read(OLD/'audit/dense10b_expected_fingerprints.json')
    history=[]
    with (RUN/'metrics.jsonl').open() as f:
        for i,line in enumerate(f):
            a=json.loads(line)
            assert a['optimizer_step']==i+1
            assert [a['global_sample_mask_sha256'],a['effective_tokens_per_update'],a['tokens_seen']]==expected[i]
            history.append([*expected[i],a['learning_rate'],a['lm_loss'],a['global_sample_id_sha256']])
            if a['tokens_seen']==TOKENS[1]:break
    assert len(history)==3816 and history[1907][2]==TOKENS[0] and history[3815][2]==TOKENS[1]
    src=ROOT.parent
    val=src/'20261109_teacher_routing_signal_concentration/data/EVAL_tokens.npy'
    labels=src/'1119_a0_sae_relations/analysis/final-20261119/eval-labels.npz'
    ref=src/'1118_narrow_expert_train/runs/A0/reference/eval_003816.json'
    assert sha(val)==read(ref)['target_sha256']=='bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097'
    assert sha(labels)=='c8334c3f6c8104f1c8164922edc7b1e5202fd22f28f711c2cc20f94b9a09b34b'
    old=[src/'20261111_learn_forget_figures/positions/MoE_000500000000.npz',Path(read(ref)['position_file'])]
    assert sha(old[1])==read(ref)['position_sha256']
    tokens=np.load(val)
    assert len(tokens)==1024*2048+1
    words=np.load(labels)['words'].reshape(1024,2048)
    ranks=src/'1118_narrow_expert_train/1118-training-unigram.npz'
    with np.load(ranks) as f:
        np.testing.assert_array_equal(words.ravel(),np.searchsorted([500,10000],f['ranks'][tokens[1:]],side='left'))
    assert np.bincount(words.ravel()).tolist()==[1264730,595671,236751]
    base=[];manifests=[]
    for p,n,mean in zip(old,TOKENS,MEANS):
        m=RUN/'milestones'/('token_%012d'%n)/'manifest.json'
        assert read(m)['complete'] and read(m)['tokens_seen']==n
        manifests.append(m)
        with np.load(p) as f:
            loss=f['loss'].reshape(1024,2048)
            if 'seq_ids' in f:np.testing.assert_array_equal(f['seq_ids'],np.arange(1024))
        assert np.isfinite(loss).all() and abs(loss.mean(dtype='f8')-mean)<1e-9
        base.append(loss)
    BASE.mkdir()
    save(BASE/'reference.json',cfg)
    save(BASE/'initial.json',identity)
    save(BASE/'batches.json',history)
    np.save(BASE/'words.npy',words)
    np.save(BASE/'historical.npy',np.stack(base))
    shutil.copy(val,BASE/'eval.npy')
    assert sha(BASE/'eval.npy')==sha(val)
    seal(BASE,dict(id=registry_id('inputs/a0'),kind='A0 standard 1031 replay',steps=3816,
        historical_nll=MEANS,sha={str(p):sha(p) for p in [RUN/'resolved_config.json',OLD/'audit/dense10b_expected_fingerprints.json',
                  ref,val,labels,ranks,*manifests,*old]},metric_order='mask SHA256 valid tokens cumulative lr loss sample SHA256'))
    register('inputs/a0')

def config(variant):
    c=read(BASE/'reference.json')['config'].copy()
    assert c['model']['gradient_checkpointing']==False and c['micro_batch_size']==16 and c['gradient_accumulation_steps']==2
    c.update(arm=variant,window=16,scope='paired comparison against native October 31 A0',
       max_steps=3816,target_tokens=1_000_000_000,milestone_tokens=list(TOKENS),validation_every_updates=500,
       checkpoint_every_updates=500,keep_last_n_checkpoints=1,rematerialize_first_seven=True,objective='mean next-token NLL over valid targets',
       loss_registry=dict(aux_balance='NOT_APPLICABLE, original global expert-count bias step, no loss term'),
       evaluation='fixed 1024 x 2048 EVAL, words by historical training-token rank, first within 2048 prefix')
    return c

if __name__=='__main__':pack()

