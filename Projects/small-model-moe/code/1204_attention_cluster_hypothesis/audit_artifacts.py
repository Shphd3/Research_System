"""Reaggregate decisive results and write checksummed artifact lineage."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from panel import LENGTH, OLD, OUT, SPLITS, key


MODELS = ('qwen3', 'qwen35')
MODEL_INPUTS = ['model_qwen3_0p6b_base_official_a5', 'tokenizer_qwen3_0p6b_base_official_a5',
                'model_qwen35_2b_base', 'dclm_raw_holdout_global02',
                'data_dclm_global01_local0_shard1_jsonl_20261121',
                'dclm_crosscoder_selected_raw_1b_candidates_20261013',
                'analysis_qwen3_qwen35_sae_representation_hypotheses_20261204']
OUTPUT_ASSETS = ['sae_qwen3_0p6b_l15_preqkv_4x_top32_20261204',
                 'sae_qwen35_2b_l15_preqkv_4x_top64_20261204',
                 'analysis_qwen_pair_l15_preqkv_sae_cluster_hypotheses_20261204']


def csv_rows(file):
    with file.open(newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        while part := f.read(4*1024*1024):
            digest.update(part)
    return digest.hexdigest()


def document_audit():
    roster = csv_rows(OUT/'documents.csv')
    previous = json.loads((OLD/'extraction_manifest.json').read_text())['splits']
    previous = [item for split in previous.values() for item in split]
    for attr in ('doc','text_sha256','qwen3_sha256','qwen35_sha256'):
        identities = {row[attr] for row in roster}
        assert len(identities) == sum(SPLITS.values())
        legacy_key = attr.replace('_sha256','_prefix_sha256') if attr.startswith('qwen') else attr
        assert not identities.intersection(str(row[legacy_key]) for row in previous)
    for split, n in SPLITS.items():
        rows = [row for row in roster if row['split']==split]
        with np.load(OUT/f'input_{split}.npz') as data:
            assert len(rows)==n and np.array_equal([int(r['doc']) for r in rows],data['docs'])
            for arm in MODELS:
                assert data[arm].shape == (n,LENGTH+1)
                assert [key(tokens) for tokens in data[arm]] == [r[f'{arm}_sha256'] for r in rows]
                x = np.load(OUT/arm/f'h_{split}.npy',mmap_mode='r')
                assert x.shape == (n,LENGTH,1024 if arm=='qwen3' else 2048)
    return np.array([int(r['doc']) for r in roster if r['split']=='fresh'])


def statistic_audit(docs):
    checks = []
    for arm in MODELS:
        for count in (8,32):
            freq = OUT/'frequency'/f'groups{count}'
            label_dir = OUT/'routing'/f'groups{count}'
            with np.load(freq/f'{arm}_token_ppmi_joint_raw.npz') as data:
                assert np.array_equal(data['docs'],docs)
                marginal = data['marginal'].sum(0)/(len(docs)*LENGTH)
                joint = data['joint'].sum(0)/(len(docs)*LENGTH)
                a,b = data['a'],data['b']
            rates = [x for x in csv_rows(freq/f'{arm}_rank_frequency.csv') if x['method']=='token_ppmi']
            assert np.allclose([float(x['heldout_rate']) for x in rates],marginal[[int(x['group']) for x in rates]])
            pairs = [x for x in csv_rows(freq/f'{arm}_pairs.csv') if x['method']=='token_ppmi']
            assert np.allclose([float(x['joint']) for x in pairs],joint)
            assert np.allclose([float(x['product']) for x in pairs],marginal[a]*marginal[b])
            with np.load(label_dir/f'{arm}_coverage_raw.npz') as scored:
                assert np.array_equal(scored['docs'],docs)
                hidden = scored['refit__token_ppmi__hidden'][1,1].sum()/scored['refit__total'][1].sum()
            rows = csv_rows(label_dir/f'{arm}_coverage.csv')
            verified = next(float(r['score']) for r in rows if r['metric']=='events' and r['control']=='hidden'
                            and r['k']=='2' and r['method']=='token_ppmi' and r['tail_set']=='refit')
            assert np.isclose(hidden,verified)
            for space in ('h','q','k'):
                rank = OUT/'rank'/f'groups{count}'/f'{arm}_token_ppmi_{space}'
                with np.load(rank.with_name(rank.name+'_raw.npz')) as data:
                    assert np.array_equal(data['docs'],docs)
                    assert data['positions'].shape == (len(docs),2)
                    retained = data['observed_local'][:,data['grid'].tolist().index(64)].sum()/data['observed_total'].sum()
                expected = next(float(r['retained']) for r in csv_rows(rank.with_name(rank.name+'_summary.csv'))
                                if r['rank']=='64' and r['partition']=='observed')
                assert np.isclose(retained,expected)
            checks.append(dict(model=arm, group_count=count, marginal_and_joint_match=True,
                               conditional_rank_reaggregation=True, top2_hidden_events=float(hidden)))
        with np.load(OUT/'attention'/f'{arm}_score_raw.npz') as raw:
            assert np.array_equal(raw['docs'],docs)
            n = raw['repeat_rare20__n_queries'].sum()
            impact = (raw['fitted_separate__repeat_rare20__prob_sum']-
                      raw['fitted_one__repeat_rare20__prob_sum']).sum()/n
        key = 'fitted_separate_minus_fitted_one__repeat_rare20__prob_sum'
        result = next(r for r in csv_rows(OUT/'attention'/f'{arm}_score_results.csv') if r['metric']==key)
        assert np.isclose(impact,float(result['estimate'])) and n==float(result['denominator'])
        checks.append(dict(model=arm, rare_query_count=int(n), paired_softmax_delta=float(impact)))
    return checks


def manifest():
    docs = document_audit()
    checks = statistic_audit(docs)
    weights = [line.split()[0] for line in (OUT/'actual_model_sha256.txt').read_text().splitlines()]
    assert len(weights)==9 and all(weights[i]==weights[i+1] for i in (0,2,4))
    audit = dict(panel_docs=sum(SPLITS.values()), holdout_docs=len(docs), tokens_per_doc=LENGTH,
                 independent_of_previous=True, qwen35_runtime_weights_config_tokenizer_match=True,
                 decisive_reaggregation=checks)
    (OUT/'result_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    code = Path(__file__).resolve().parent
    old_code = code.parent/'1203_qwen_representation_hypothesis'
    emit = list(code.glob('*.py')) + [old_code/file for file in ('group_fit.py','group_score.py','group_frequency.py',
                                                                 'structure_audience.py','structure_io.py')]
    files = [OUT/file for file in ('documents.csv','panel.json','actual_model_sha256.txt','inputs_strict.json',
                                  'scale_sensitivity.csv','result_audit.json')]
    files += list(OUT.glob('input_*.npz')) + list(OUT.glob('*_decoder.npy'))
    for arm in MODELS:
        files += list((OUT/arm).glob('*')) + list(OUT.glob(f'{arm}_*.npz'))
    for directory in ('frequency','rank','routing','attention','figures','structure'):
        files += [f for f in (OUT/directory).rglob('*') if f.is_file()]
    for file in sorted((OUT/'figures').glob('*.png')):
        with Image.open(file) as im:
            im.verify()
        pdf = file.with_suffix('.pdf')
        with pdf.open('rb') as stream:
            assert stream.read(5) == b'%PDF-'
    objects=[]
    for file in sorted(files):
        n=file.stat().st_size
        assert n>0, file
        objects.append(dict(path=str(file.relative_to(OUT)), bytes=n, sha256=sha(file) if n<150_000_000 else None))
    data = dict(name='Qwen SAE clusters at the native pre-attention input, 2026-12-04 CST',
                input_assets=MODEL_INPUTS, layer_zero_based=15, split_documents=SPLITS, positions_per_doc=LENGTH,
                output_assets=OUTPUT_ASSETS,
                access_snapshot=str(code.parents[3]/'assets'/'checks'/'access_snapshot_20261204_attention_clusters.json'),
                sampling='Unique original SHA256 and both native 64-token prefix hashes across all splits and prior panel',
                resources='Local NVIDIA H100 MIG 3g.40GB, frozen language models',
                code={str(f):sha(f) for f in emit}, files=objects,
                hash_scope='Every source script and payload below 150 MB is hashed. Larger activations carry declared sizes and split/schema checks. Native weights and tokenizers are hashed in actual_model_sha256.txt.',
                review='Measured, no human scientific acceptance encoded. Main rank results use FP64.')
    (OUT/'artifact_manifest.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    manifest()
