"""Continue one E1 arm from a sealed model and AdamW state."""
import argparse
from contextlib import contextmanager, nullcontext
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from e1_model import (ACTIVE_FIXED_GATES, ACTIVE_GATES, ACTIVE_INPUT_GATES,
                      ADVANTAGE_METRICS, ALL_READ_GATES, ALL_RECALL_GATES, CHOICE_GATES, COMPLEMENT_GATES, CONTENT_GAIN_SIDES,
                      CONTEXT_FFN_GATES,
                      CONTEXT_READ_GATES, DEMAND_GATES, E1, EVIDENCE_FFN_GATES, FEATURE_GATES, FFN_CONTEXT_MODES, FFN_PAIR_WIDTH,
                      KEY_STEER_GATES, PRECISION_GATES, SCORE_GATES, SEPARATE_CONF_GATES, SEPARATE_DUAL_GATES, SEPARATE_GATES,
                      SOFT_MATCH_GATES, SOFT_READ_GATES, SOFT_WRITE_GATES,
                      GAIN_SIDES, GATE_SIGNALS, GATE_SIGNAL_EPS, HISTORY_FFN_GATES, HISTORY_QUERY_GATES, MASS_GATES,
                      PAIR_REUSE_GATES, PART_GATES,
                      QUERY_EXCLUSION_MODES, RECALL_FFN_GATES,
                      PRIMARY_EXPERT_GATES, RANK_GAIN_SIDES, RELATIVE_PAIR_REUSE_GATES, RELATIVE_REUSE_GATES,
                      REUSE_GATES, ROUTES, SUPPLY_GATES, VECTOR_GATES, WEIGHT_REUSE_GATES,
                      query_basis_sha256, split_loss)
import e10_write
import e16_nested
import e51_write
from e52_complement import FIXED_GATES, INPUT_GATES
import e66_velocity
import e70_train
import e76_focus
import e81_write
import e82_policy
import e86_split
import e89_credit
import e93_fallback
import e94_detail
import e95_signed
import e7_transfer
import e9_task
import nat_data as data
import nat_report as report
from nat_train import ids, per_position_ce
import sae_collect as sae


FIELDS = {'lm', 'corpus', 'train_start', 'test_start', 'test_rows', 'batch', 'mix', 'review',
          'eval_steps', 'mode', 'seed', 'lr', 'adapter_lr', 'spread', 'offset', 'public', 'cut', 'stride'}
N8E = 'remote/n8e/results'
E70_SEEDS = {'e70a2': 2841, 'e70b': 2842}
CORPUS_FILES = ('train.npy', 'train_index.npy', 'groups.npy')
E2E_CORPUS = 'inputs/dclm_e2e'
E2E_CORPUS_ID = 'um1217_inputs_dclm_e2e'
E2E_CORPUS_SHA256 = 'f7465fcb09c33a7a349cacd58e47c6515854d22b5f3d8eae26f15646edd01166'
E2E_RANGES = {
    'previous': (0, 303970),
    'e2e_train': (303970, 566114),
    'e2e_dev': (566114, 582498),
    'e2e_test': (582498, 648034),
}
PARENT_STEPS, PARENT_TOKENS = 2048, 16_777_216
BALANCE = .01
PROBE_COUNTS = ('probe_sites', 'probe_supervised', 'probe_admitted', 'trial_positions', 'upper_trial_positions')
CREDIT_OPTIONS = {'mix_credit', 'mix_extra', 'review_credit'}
ROUTER_CREDIT_METHODS = ('within', 'mass', 'lm', 'first')
ROUTER_CREDIT_PROBE = 'One factual forward, one full backward and one adapter VJP per update. No counterfactual trials.'
FIRST_WEIGHTED_METHODS = ('first_ready', 'first_unready', 'first_rotate')
FIRST_E23_METHODS = ('first_raw', *FIRST_WEIGHTED_METHODS)
FIRST_CREDIT_METHODS = ('first_tail', 'first_choice', *FIRST_E23_METHODS)
FIRST_WEIGHT_SMOOTHING = .1
ECHO_CREDIT_METHODS = ('echo_cut', 'echo_roll')
ECHO_ADJUST_METHODS = ('echo_adjust', 'echo_adjust_roll')
CREDIT_FIELDS = ('credit_raw', 'credit_coefficient', 'credit_weighted', 'credit_denominator', 'credit_count')
TRANSFER_OPTIONS = {'transfer_method', 'transfer_coefficient'}
TASK_OPTIONS = {'task_method', 'task_coefficient'}
TRANSFER_LOSS = ('transfer_raw', 'transfer_coefficient', 'transfer_weighted')
TRANSFER_COUNTS = ('transfer_layer', 'transfer_eligible', 'transfer_supervised', 'transfer_clock')
TRANSFER_DIAGNOSTICS = ('transfer_acc', 'transfer_null_acc', 'transfer_gain', 'transfer_cur_gain',
                        'transfer_oracle', 'transfer_agree')
TRANSFER_FIELDS = (*TRANSFER_LOSS, *TRANSFER_COUNTS, *TRANSFER_DIAGNOSTICS, 'transfer_supervised_fraction')
RESIDUAL_BUDGET = ('Every position computes the full gate and all three private A and B projections. '
                   'Nominal split counts include the gate plus one A/B pair for a private route, '
                   'or the gate alone for public. Continuous nominal counts include all adapter parameters. '
                   'Native FFNs execute all expert matrix products.')
ROW_OPTIONS = ('row_source', 'row_scope', 'row_scale')
ROW_TABLES = {'input': 'tok_emb', 'output': 'lm_head'}
VELOCITY_COUNTS = ('e66_enabled', *(f'e66_{key}' for key in e66_velocity.COUNT_FIELDS))
VELOCITY_VALUES = tuple(f'e66_{key}' for key in e66_velocity.VALUE_FIELDS)
PROJECTION_SCALES = {'qk_scale', 'v_scale'}
HEAD_WRITE_FIELDS = ('head_write_active', 'head_write_parameters')
QUERY_TEACHERS = ('ce', 'echo', 'shuffle')
QUERY_COEFFICIENT = .01
QUERY_LOSS_FIELDS = ('query_raw', 'query_coefficient', 'query_weighted')
QUERY_FIELDS = (*QUERY_LOSS_FIELDS, 'query_target_count', 'query_mass', 'query_weighted_target')
PROJECTION_SCOPE = {
    'qk_lr': 'Every layer.attn.q_proj.weight and layer.attn.k_proj.weight',
    'v_lr': 'Every layer.attn.v_proj.weight',
}


def parent_asset(cfg):
    lm = cfg.get('lm')
    return f'analysis/{lm}' if lm in E70_SEEDS else N8E


def parent_prefix(cfg):
    lm = cfg['lm']
    assert Path(lm).name == lm and lm not in ('', '.', '..')
    return Path('train') if lm in E70_SEEDS else Path('train') / lm


def parent_files(cfg):
    prefix = parent_prefix(cfg)
    files = tuple((prefix / name).as_posix() for name in ('config.json', 'metrics.json', 'final.pt'))
    return (*files, 'template_config.json') if cfg['lm'] in E70_SEEDS else files


def read_parent(u, root, manifest, cfg, original_sha):
    config_file, metrics_file, checkpoint, *template = parent_files(cfg)
    config, metrics = (u.read(root / name) for name in (config_file, metrics_file))
    assert config['asset_hash'] == original_sha and config['lb'] == BALANCE
    assert metrics['sha'] == manifest['files'][checkpoint]
    if template:
        assert manifest['kind'] == 'v5_e70_train'
        seed = E70_SEEDS[cfg['lm']]
        origin = manifest['parent']
        assert origin['path'] == N8E
        assert origin['files'][e70_train.TEMPLATE] == manifest['files'][template[0]]
        assert config == manifest['config'] == e70_train.config_for(u.read(root / template[0]), seed)
        assert manifest['input']['path'] == sae.ORIGINAL_CORPUS
        assert manifest['input']['manifest_sha256'] == original_sha
        stream, info = manifest['stream'], metrics['info']
        assert stream['protocol'] == config['e70_protocol']
        assert (info['stream'], info['post']) == (stream['train_sha256'], stream['dev_sha256'])
        assert (info['steps'], info['budget'], info['cursor'], info['seed']) == (PARENT_STEPS, PARENT_TOKENS, 0, seed)
        final = manifest['stages'][-1]
        assert (final['step'], final['tokens'], final['checkpoint'], final['config']) == (
            PARENT_STEPS, PARENT_TOKENS, checkpoint, config_file)
        assert (final['sha'], final['fingerprint']) == (metrics['sha'], metrics['final'])
        # Verify the archived sources against their own seal, across code revisions.
        sources = {f'src/{Path(path).name}': sha for path, sha in manifest['code'].items()}
        assert {'src/e70_train.py', 'src/engine.py', 'src/per_layer.py', 'src/pyramid.py'} <= sources.keys()
        assert all(manifest['files'][name] == sha for name, sha in sources.items())
        u.check_files(root, sources)
    return config, metrics


def corpus_path(cfg):
    corpus = cfg['corpus']
    if corpus == 'dclm_e2e':
        return E2E_CORPUS
    assert corpus == 'dclm_extra', 'invalid E1 corpus'
    return sae.EXTRA_CORPUS


def corpus_reserved_end(cfg):
    return E2E_RANGES['previous'][1] if corpus_path(cfg) == E2E_CORPUS else sae.EXTRA_TRAIN[0]


def validate_corpus(cfg):
    if corpus_path(cfg) == sae.EXTRA_CORPUS:
        sae.validate_corpus(cfg)
        return
    train_start, test_start = cfg['train_start'], cfg['test_start']
    train_stop = train_start + cfg['batch'] * (cfg['mix'] + cfg['review'])
    test_stop = test_start + cfg['test_rows']
    lo, hi = E2E_RANGES['e2e_train']
    assert lo <= train_start < train_stop <= hi, 'outside e2e training split'
    assert any(lo <= test_start < test_stop <= hi for lo, hi in
               (E2E_RANGES['e2e_dev'], E2E_RANGES['e2e_test'])), 'test must fit within e2e development or locked test'


def verify_corpus_manifest(cfg, manifest, digest):
    if corpus_path(cfg) == sae.EXTRA_CORPUS:
        sae.verify_extra_manifest(manifest, digest)
        return
    assert digest == E2E_CORPUS_SHA256, 'wrong dclm_e2e manifest SHA256'
    assert (manifest['id'], manifest['kind'], manifest['train'], manifest['vocab'], manifest['span']) == (
        E2E_CORPUS_ID, 'natural', E2E_RANGES['e2e_test'][1], 8192, data.SPAN)
    assert manifest['source']['previous_manifest_sha256'] == sae.EXTRA_CORPUS_SHA256
    ranges = {name: (item['start'], item['stop']) for name, item in manifest['ranges'].items()}
    assert ranges == E2E_RANGES, 'wrong dclm_e2e manifest ranges'


def mass_settings(cfg):
    return dict(rule=cfg['mass_rule'], bootstrap_step=1, bootstrap_rule='free', groups=ROUTES,
                group_source='Detached top route at the same source position. Split uses the factual winner. '
                             'Continuous uses the argmax of the scores used for its coefficients.',
                definition='Start with native public-key causal SDPA and add an FP32 correction. Free uses corrected '
                           'attention. Within preserves public group mass. Between preserves public within-group '
                           'conditional probabilities. Only training update one uses the bootstrap rule. '
                           'All evaluations and deployment use the configured rule.')


def mass_group_columns(layer):
    return tuple(f'mass_l{layer}_g{group}' for group in range(ROUTES))


def mass_trace_fields(depth):
    return ('mass_bootstrap', *(key for layer in range(depth) for key in mass_group_columns(layer)))


def row_update_settings(cfg):
    return dict(source=cfg['row_source'], parameter=f"base.{ROW_TABLES[cfg['row_source']]}.weight",
                scope=cfg['row_scope'], scale=cfg['row_scale'], phase='mix',
                definition='Scale the selected rows of the actual AdamW parameter displacement, including weight '
                           'decay. Tail rows have sealed vocabulary group greater than 1. All selects the full '
                           'table. Other rows take their native AdamW step. Moments and clocks use native AdamW. '
                           'Scale one and review use the native update directly.')


def gate_signal_settings(cfg):
    signal = cfg['gate_signal']
    source = {'prior_ffn': 'weighted MoE output before residual addition',
              'prior_read': 'attention read after the output projection before residual addition'}[signal]
    return dict(signal=signal, source=source, rms_epsilon=GATE_SIGNAL_EPS,
                definition='Above layer zero, the factual gate reads the already computed previous-layer output '
                           'at the same input position, detached and normalized by parameter-free FP32 RMS. '
                           'The gate sees the factual output regardless of the previous layer’s route. '
                           'Layer zero uses its native gate input.' +
                           ('' if 'reuse_gate' in cfg else ' Private projections use the current layer input.'))


SELECTED_FFN_BUDGET = ('Nominal selected parameters count two expert FFNs per token and the full gate when present. '
                       'Each layer executes only the selected expert FFNs, with one native causal attention read.')


def selected_ffn_budget(cfg):
    if 'q_fallback' in cfg:
        factual = {key: value for key, value in cfg.items() if key != 'q_fallback'}
        return (selected_ffn_budget(factual) + ' Add one FP32 width-to-one Q coefficient projection at layer '
                'index 4. Count its weight and bias in total and active parameters. Mix adds a '
                'weight-gradient product. Review has no coefficient backward.')
    if cfg.get('reuse_gate') in DEMAND_GATES:
        return (SELECTED_FFN_BUDGET + ' Share one FP32 soft_detach match per model call and execute one '
                'successor-value product per layer. Count the (D+1)-to-heads read gate and one FP32 '
                '(D+4)-to-1 demand projection per layer and position, including biases in parameter counts. '
                'Prefix feature reductions, scaling and the local backward dot product add elementwise work. '
                'There are no extra attention or expert calls.')
    if cfg.get('reuse_gate') in EVIDENCE_FFN_GATES:
        return (SELECTED_FFN_BUDGET + ' Count a full (D+1)-to-heads read gate and D-to-E evidence gate '
                'per layer, including biases. Share one FP32 prefix match across layers. Each layer uses one '
                'soft_detach successor-value product and one additional FP32 D-by-D output projection '
                'of the actual head-read change per position. Count the additional projection in matrix FLOPs.')
    if cfg.get('reuse_gate') in ACTIVE_GATES:
        return ('Count all E*E*(IN+1) adapter parameters per layer. Nominal selected parameters include '
                'two expert FFNs and the primary block of E*(IN+1) adapter parameters per token, including '
                'the row whose score is replaced by the native primary score. IN is the configured gate '
                'input width. Execute two sparse dispatches and one native causal attention read per layer.')
    if cfg.get('reuse_gate') in COMPLEMENT_GATES:
        return (SELECTED_FFN_BUDGET + ' Count one full D-to-E affine gate per layer. '
                'Dispatch N primary assignments and N partner assignments. Score all experts with '
                'a factored projection and form the channel increment for the selected partner only.')
    if cfg.get('reuse_gate') in FEATURE_GATES:
        inputs = ('Selected experts receive native inputs.' if cfg['reuse_gate'] == 'feat_select' else
                  'Construct feature-corrected inputs only for the two selected experts.')
        return (SELECTED_FFN_BUDGET + ' Count one full D-to-E affine gate per layer. '
                'Score all experts and execute one dispatch of 2N assignments. ' + inputs)
    if cfg.get('reuse_gate') in MASS_GATES:
        return (SELECTED_FFN_BUDGET + ' The gate scores four experts per token. Two selected experts receive '
                'native inputs and execute in one dispatch with signed mixture coefficients.')
    if cfg.get('reuse_gate') in PRECISION_GATES:
        budget = (SELECTED_FFN_BUDGET + ' Count the full (D+1)-to-heads gate per layer and one shared '
                  '(D+4)-to-4 affine adjuster, including every weight and bias. Compute one FP32 '
                  'embedding similarity product per model call, with at most four rows in cached decode. '
                  'Use coarse and adjusted probabilities and one weighted value read per layer. '
                  'FFN dispatch uses native Top-2.')
        condition = {
            'prec_query': ' The adjuster receives only query features and bias.',
            'prec_relation': ' The adjuster receives only coarse relation features and bias.',
            'prec_global': ' The zero-input adjuster uses only its bias.',
            'prec_short': ' The last two adjuster outputs do not enter the match logits.',
        }.get(cfg['reuse_gate'], '')
        return budget + condition
    if cfg.get('reuse_gate') in SCORE_GATES:
        budget = (SELECTED_FFN_BUDGET + ' Count one full (D+1)-to-heads affine gate per layer and one shared '
                  'FP32 prefix match per model call. Math SDPA uses a per-head query-by-key mask and materializes '
                  'dense score intermediates. Timing and memory include this cost in every E64 arm.')
        if cfg['reuse_gate'] == 'score_gram':
            budget += ' Include one weighted rotated-key product per layer for the pull_key query correction.'
        return budget
    if cfg.get('reuse_gate') in KEY_STEER_GATES:
        budget = (SELECTED_FFN_BUDGET + ' Count the full (D+1)-to-heads affine gate per layer. '
                  'Compute one shared FP32 prefix match per model call and one weighted rotated-key '
                  'product per layer before SDPA. Use native values in SDPA and native Top-2 dispatch.')
        if cfg['reuse_gate'] == 'pull_const':
            budget += ' The affine gate runs with zero features and uses only its biases.'
        return budget
    if cfg.get('reuse_gate') in SEPARATE_GATES:
        rule = cfg['reuse_gate']
        width = '2H' if rule in SEPARATE_DUAL_GATES else 'H'
        relation = ' Count 2H additional per-head relation weights per layer.' if rule in SEPARATE_CONF_GATES else ''
        content = (' Skip the weighted value product in every layer.' if rule == 'sep_scale' else
                   ' Compute one weighted value product per layer.')
        return (SELECTED_FFN_BUDGET + f' Count the full (D+1)-to-{width} affine gate per layer.'
                + relation + ' Compute one shared FP32 prefix match per model call.' + content
                + ' FFN dispatch uses native Top-2.')
    if cfg.get('reuse_gate') in (*SOFT_READ_GATES, *SOFT_WRITE_GATES):
        budget = (SELECTED_FFN_BUDGET + ' Count the full (D+1)-to-heads affine gate per layer. '
                  'Compute one shared FP32 prefix match per model call and one weighted value read per layer. '
                  'Cached decoding forms only the current match row and, when used, its left-neighbor row. '
                  'FFN dispatch uses native Top-2.')
        if cfg['reuse_gate'] == 'soft_bias':
            budget += ' The zero-input gate uses only its biases.'
        if 'focus' in cfg:
            width = 2 if 'part' in cfg['focus'] else 4
            budget += (f' In one layer execute a D-to-{width}*head_dim correction projection and one FP32 '
                       'D-to-1 gate product per position. Both correction branches and all trainable '
                       'gate coefficients count as nominal active parameters. Fixed coefficients are buffers.')
            if 'writer' in cfg['focus']:
                budget += (' In mix, redistribute the Q projection gradient using two batched matrix products '
                           'and one matrix product. Deployment adds no work for the writer.')
        return budget
    if cfg.get('reuse_gate') in ALL_READ_GATES:
        budget = (SELECTED_FFN_BUDGET + ' The read gate mixes each attention head with one indexed native value. '
                  'FFN dispatch uses native Top-2.')
        if cfg['reuse_gate'] in (*CONTEXT_READ_GATES, 'rec_match_half'):
            budget += ' The read gate includes one additional input weight per head.'
        return budget
    if cfg.get('reuse_gate') in RECALL_FFN_GATES:
        return (SELECTED_FFN_BUDGET + ' The recall gate scores four experts using one shared recalled embedding '
                'per position. Only the two selected slots form expert inputs and execute projections.')
    if cfg.get('reuse_gate') in PART_GATES:
        return ('Nominal selected FFN width is 4 × H/2 = 2H per token, plus one full gate. '
                'Each layer runs two full-width paired slots and one native causal attention read.')
    if cfg.get('reuse_gate') in CONTEXT_FFN_GATES:
        return (SELECTED_FFN_BUDGET + ' The context gate scores four experts per token. '
                'Expert inputs are formed for the two selected slots in one dispatch.')
    if cfg.get('reuse_gate') in VECTOR_GATES:
        return SELECTED_FFN_BUDGET + ' The mixture reads only the two selected gate rows per token.'
    if cfg.get('reuse_gate') in SUPPLY_GATES:
        return (SELECTED_FFN_BUDGET + ' The input gate scores all four experts per token. '
                'Only the two native selections execute FFNs, in one dispatch.')
    if cfg.get('reuse_gate') in CHOICE_GATES:
        return (SELECTED_FFN_BUDGET + ' The partner gate scores four experts per token. '
                'Only the native primary and the chosen partner execute FFNs, in one dispatch.')
    if cfg.get('reuse_gate') in HISTORY_FFN_GATES:
        return (SELECTED_FFN_BUDGET + ' The history gate scores four experts per token. '
                'The two selected experts execute in one dispatch.')
    return SELECTED_FFN_BUDGET


def ffn_execution_settings(cfg):
    if cfg.get('reuse_gate') in PART_GATES:
        settings = ffn_execution_settings(dict(cfg, reuse_gate='hist_pair'))
        settings['dispatch'] = ['Dispatch 2N paired slots in one pass, grouped by the ordered pair of expert IDs.']
        return settings
    if cfg.get('reuse_gate') in CONTEXT_FFN_GATES:
        settings = ffn_execution_settings(dict(cfg, reuse_gate='hist_pair'))
        settings['dispatch'] = ['Dispatch 2N selected assignments in one pass using slot-specific inputs.']
        return settings
    if cfg.get('reuse_gate') in FEATURE_GATES:
        return dict(method=cfg['ffn_execution'], dispatch=['Dispatch 2N selected assignments in one pass.'],
                    definition='N is the number of input tokens in the layer. Execute only assigned rows in both '
                               'expert projections. Use the same path for training and evaluation.')
    single_dispatch = cfg['mode'] == 'standard' or cfg.get('reuse_gate') in (*VECTOR_GATES, *SUPPLY_GATES,
                                                                          *ALL_READ_GATES)
    if cfg.get('reuse_gate') in ACTIVE_GATES:
        dispatch = ['Dispatch N native primary assignments and score partners by primary expert group.',
                    'Dispatch N partner assignments using the same norm2 inputs.']
    elif cfg.get('reuse_gate') in COMPLEMENT_GATES:
        dispatch = ['Dispatch N native primary assignments.',
                    'Dispatch N partner assignments using native FFN inputs.']
    elif cfg.get('reuse_gate') in CHOICE_GATES:
        dispatch = ['Dispatch 2N assignments in one pass, with the native primary and the chosen partner.']
    elif cfg.get('reuse_gate') in RECALL_FFN_GATES:
        dispatch = ['Dispatch 2N selected assignments in one pass using recalled slot-specific inputs.']
    elif cfg.get('reuse_gate') in (*HISTORY_FFN_GATES, *MASS_GATES):
        dispatch = ['Dispatch the selected Top-2, 2N assignments in one pass.']
    else:
        dispatch = (['Native Top-2 dispatches 2N assignments in one pass.'] if single_dispatch else
                    ['Dispatch N native primary assignments first and N partner assignments second.',
                     'Read the primary output for the gate when configured and reuse it in the mixture.'])
    return dict(method=cfg['ffn_execution'], dispatch=dispatch,
                definition='N is the number of input tokens in the layer. Execute only assigned rows in both '
                           'expert projections. Use the same path for training and evaluation.')


def ffn_write_settings(cfg):
    return dict(method=cfg['ffn_write'], parameter='base.layers.*.expert_w2',
                phase='Mix and review training forwards', coin_seed=e51_write.COIN_SEED,
                definition='Use the two factual selected outputs in dispatch slot order. Let p be their '
                           'selected softmax and g the gradient of the layer mixture. Support favors slot 0 '
                           'when g dot (v0 - v1) is negative and slot 1 when it is positive. Repair reverses '
                           'this choice. A zero slope uses p. Coin chooses one slot uniformly per token with '
                           'a private device generator seeded by coin_seed + config seed + (step - 1) * '
                           'depth + zero-based layer, modulo 2**64. Equal uses a uniform target. W2 receives '
                           'g times the mean of p and the target, cast to the expert output dtype. Native uses '
                           'the original backward. Other gradients are factual before clipping. The existing '
                           'global base clip uses the resulting gradients. Each layer dispatches once.')


def reuse_gate_settings(cfg):
    rule = cfg['reuse_gate']
    if rule in DEMAND_GATES:
        train_scale = {'need_fixed': '.5', 'need_post': '1'}.get(rule, 'p')
        eval_scale = '.5' if rule == 'need_fixed' else 'p'
        gradient = {
            'need_fixed': 'Zero demand gradient through the constant scale.',
            'need_ce': 'Ordinary gradient of the factual objective through p.',
        }.get(rule, 'Replace only the demand logit VJP with .5*abs(u)*(p-1[u>0]).')
        return dict(site=rule, match_rule='soft_detach', detach_match=True, adapter_lr=cfg['adapter_lr'],
                    initialization='Both gates have zero FP32 weight and bias.',
                    train_scale=train_scale, eval_scale=eval_scale, demand_backward=gradient,
                    teacher_roll=int(rule == 'need_roll'),
                    demand_input=('All-zero D+4 vector.' if rule == 'need_bias' else
                                  'Detached RMS-normalized norm1 input followed by real mass, left cue, '
                                  'sum of squared match probabilities and mean head cosine of A and recalled V. '
                                  'Scale the four appended scalars by sqrt(D).'),
                    definition='Use one native causal SDPA read A and the soft_detach successor-value product. '
                               'Build delta with the original split cue gate at 0.5*tanh strength. '
                               'Add scale*delta to A in FP32 then cast to the attention dtype. p is the sigmoid '
                               'of the demand logit. The delta adjoint is scale*G. The stopped teacher u is '
                               'the negative dot of G and delta over heads and channels at each position. '
                               'G comes from the factual CE plus balance backward. Roll shifts only u by one '
                               'batch row. Evaluation uses the stated forward scale. FFN routing is native.')
    if rule in EVIDENCE_FFN_GATES:
        settings = reuse_gate_settings(dict(cfg, reuse_gate='soft_detach'))
        settings['site'] = settings['signal']['signal'] = rule
        settings.update(read_rule='soft_detach', evidence_initialization='Zero FP32 weight and bias',
                        evidence_direction='Detached FP32 normalize(W_o merge_heads(B-A)), epsilon 1e-6. '
                                           'A is native SDPA and B is the actual soft_detach read.',
                        evidence_features='Detached FP32 RMS-normalized norm2 input' if rule == 'ev_hidden' else 'sqrt(D)*u',
                        evidence_scores='s=r+detach(m)*tanh(evidence(features)). r is the native router and m is real match mass.',
                        selection='Keep native Top-2 in primary-first order.' if rule == 'ev_fixed' else
                                  'Keep the native primary and select the best partner under s using E32 Top-2 tie handling.',
                        mixture_weights='On the selected pair, p=softmax(r) and q=softmax(s). Trace weights report p.',
                        mixture=('Yp + sum_i (q_i-p_i)*F_i(x)' if rule == 'ev_scalar' else
                                 'Yp + d*sum_i (q_i-p_i)*dot(d,F_i(x)). d is u rolled by one channel.'
                                 if rule == 'ev_rotate' else 'Yp + u*sum_i (q_i-p_i)*dot(u,F_i(x)).'),
                        arithmetic='Form Yp with native expert output precision. Form the residual in FP32 and cast '
                                   'it before addition. Balance uses actual selected loads and native full-router probabilities.')
        settings['definition'] = settings['definition'].removesuffix(' FFN routing and inputs are native.')
        settings['definition'] += ' The FFN inputs remain native to the resulting residual stream.'
        return settings
    if rule in ACTIVE_GATES:
        if rule in ACTIVE_INPUT_GATES:
            source = 'Detached FP32 RMS-normalized norm2 input.'
        elif rule == 'act_output':
            source = 'Detached FP32 RMS-normalized native primary FFN output.'
        elif rule == 'act_bias':
            source = 'Zero input of the primary GELU width.'
        else:
            source = 'Detached FP32 RMS-normalized native primary GELU activation.'
        partner = ('Keep the other native Top-2 member.' if rule in ACTIVE_FIXED_GATES else
                   'Select the highest corrected non-primary score with E32 Top-2 tie handling.')
        return dict(site=rule, signal=dict(signal=rule, source=source, rms_epsilon=GATE_SIGNAL_EPS),
                    selection='Keep the native primary. ' + partner,
                    initialization='Zero FP32 weight and bias', adapter_lr=cfg['adapter_lr'],
                    trace='Two scalar softmax weights in primary-first order and two dispatch count groups.',
                    definition='For primary i, use only block i of a per-layer Linear(IN, E*E). Compute '
                               'E corrections as 0.5*tanh(W_i*u+b_i) in FP32. Add them to the native router '
                               'scores and restore the native primary score. Softmax the two selected scores. '
                               'Both experts take the same norm2 input. Reuse the first dispatch activation '
                               'and output. Balance uses actual loads and native full-router probabilities.')
    if rule in COMPLEMENT_GATES:
        source = ('A constant vector of ones.' if rule == 'cmp_static' else
                  'Detached FP32 RMS-normalized norm2 input.' if rule in INPUT_GATES else
                  'Detached FP32 RMS-normalized output of the native primary expert.')
        partner = ('The other member of native Top-2.' if rule in FIXED_GATES else
                   'The highest-scoring non-primary expert after correction, using E32 Top-2 tie handling.')
        increment = ('p_b times 0.25*tanh(4*d_b) times F_b(x).' if rule == 'cmp_atten' else
                     '0.25*tanh(4*d_b) times F_b(x), independent of p_b.')
        return dict(site=rule, signal=dict(signal=rule, source=source, rms_epsilon=GATE_SIGNAL_EPS),
                    selection='Keep the native primary. ' + partner,
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'],
                    increment=increment, trace='Two scalar softmax weights p in primary-first order.',
                    definition='Let x be the norm2 input and u the configured signal. In FP32 define '
                               'd_e = 4*(W_e*u+b_e) and score expert e by R_e dot ((1+d_e)*x). '
                               'Keep the primary native score and softmax it with the corrected partner score. '
                               'Both experts evaluate x. Add the FP32 partner increment after casting it to '
                               'the native weighted sum dtype. The scoring and increment paths share W and b. '
                               'Balance uses actual loads and native full-router probabilities.')
    if rule in FEATURE_GATES:
        rule = cfg['reuse_gate']
        source = {'feat_self': 'Projected attention output.', 'feat_static': 'A constant vector of ones.'}
        condition = (source[rule] if rule in source else 'Layer-entry residual before attention.')
        return dict(site=rule, signal=dict(signal=rule, source=condition, rms_epsilon=GATE_SIGNAL_EPS),
                    selection='Native Top-2.' if rule == 'feat_fixed' else 'Top-2 of corrected scores.',
                    expert_input='Native norm2 input.' if rule == 'feat_select' else 'Feature-corrected norm2 input.',
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'],
                    definition='RMS-normalize detached condition u and projected read v in FP32. '
                               'Feat_static uses ones for u. Feat_shared averages W and b across experts. '
                               'For expert e, add the router projection of 4*(W_e*u+b_e)*v to its native score. '
                               'Softmax the two selected corrected scores. Form corrected inputs only for '
                               'selected experts and dispatch once. Balance uses actual loads and native probabilities.')
    if cfg['reuse_gate'] == 'rec_match_half':
        settings = reuse_gate_settings(dict(cfg, reuse_gate='rec_match'))
        settings['site'] = 'rec_match_half'
        settings['signal']['signal'] = 'rec_match_half'
        settings['definition'] += ' During evaluation, multiply alpha by 0.5 in FP32 before mixing.'
        return settings
    if cfg['reuse_gate'] == 'rec_half':
        settings = reuse_gate_settings(dict(cfg, reuse_gate='rec_head'))
        settings['site'] = 'rec_half'
        settings['signal']['signal'] = 'rec_half'
        settings['definition'] += ' During evaluation, multiply alpha by 0.5 in FP32 before mixing.'
        return settings
    if cfg['reuse_gate'] in MASS_GATES:
        rule = cfg['reuse_gate']
        condition = ('The current input token has a strictly earlier occurrence in the same row.'
                     if rule in ('mass_pair', 'mass_weight') else 'Every input position is active.')
        selection = ('Top-2 of native scores plus the correction.' if rule in ('mass_pair', 'mass_all') else
                     'Native Top-2.')
        return dict(site=rule, signal=dict(signal='norm2', rms_epsilon=GATE_SIGNAL_EPS),
                    condition=condition, selection=selection, initialization='Zero weight and bias',
                    adapter_lr=cfg['adapter_lr'],
                    definition='Compute a = 0.5*tanh(linear(detached RMS-normalized norm2 input)) in FP32. '
                               'Set a to zero at inactive positions. For ordered selected slots S, add '
                               '0.25*(a[S] - reverse(a[S])) to softmax(native scores[S]). Coefficients sum to '
                               'one and may be negative. Expert inputs are native. The gate gradient flows '
                               'through the coefficients. Balance uses actual loads and native probabilities.')
    if rule in PRECISION_GATES:
        query = rule not in ('prec_relation', 'prec_global')
        relation = rule not in ('prec_query', 'prec_global')
        return dict(site=rule, signal=dict(signal=rule, rms_epsilon=GATE_SIGNAL_EPS,
                                         source='Detached FP32 RMS-normalized norm1 input plus sqrt(D)*sum(P*S1).'),
                    initialization='Zero read gate and adjuster weights and biases', adapter_lr=cfg['adapter_lr'],
                    adjuster='One FP32 Linear(D+4, 4) in the first adapter optimizer group.',
                    query_features=query, relation_features=relation, detach_match=rule == 'prec_stop',
                    match_gains=[6., 6., 0., 0.] if rule == 'prec_short' else [6., 6., 4., 3.],
                    value_offset=1, train_strength=.5, eval_strength=.25,
                    definition='S0 through S3 compare unit embeddings at corresponding offsets 0 through 3 '
                               'to the left. Missing positions contribute zero. Coarse logits are 16*S0 - 11. '
                               'Both softmaxes use predecessors j<t and a zero-logit null slot. From real '
                               'coarse probabilities P0, form the relation input [sum(P0), sum(P0^2), '
                               'sum(P0*S1), sum(P0*S2)]. Concatenate with the current unit embedding, set '
                               'disabled inputs to zero, scale by sqrt(D), and detach the adjuster input. '
                               'Add tanh(adjuster output) times match_gains to coefficients [16, 4, 0, 0] '
                               'and subtract 11 from the resulting score. Each layer adds alpha times '
                               '(P @ successor V - sum(P)*A) to native SDPA A with live P and cue. '
                               'Prec_stop blocks embedding gradients from the match. FFN dispatch is native.')
    if rule in SCORE_GATES:
        source = 'Detached FP32 RMS-normalized norm1 input with cue scaled by sqrt(model width).'
        correction = {
            'score_local': 'Add eta*log(t+1)*S to the scaled native QK logits.',
            'score_spread': 'Add eta*log1p(t*S) to the scaled native QK logits.',
            'score_prev': 'Add eta*log(t+1)*P[t,i] to the scaled native QK logits at source i.',
            'score_gram': 'Apply the original pull_key query correction. Use a zero additive bias of the same '
                          'shape, connected to the query correction by multiplication by zero.',
        }[rule]
        return dict(site=rule, signal=dict(signal=rule, source=source, rms_epsilon=GATE_SIGNAL_EPS),
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'],
                    match_rule='soft_detach', detach_match=True, source_offset=0 if rule == 'score_prev' else 1,
                    train_strength=1., eval_strength=.5, sdpa_backend='math',
                    definition='Use one shared soft_detach match P and left cue. S[t,0]=0 and S[t,i]=P[t,i-1] '
                               'for i>0. At absolute zero-based t, eta is the head gate tanh times the configured '
                               'strength. ' + correction + ' Build the bias in FP32 and use -inf at future sources. '
                               'Execute one explicitly masked math SDPA per layer. Use original K and V, '
                               'including in cache. FFN routing and inputs are native.')
    if rule in KEY_STEER_GATES:
        source = ('Zero norm1 features and zero cue.' if rule == 'pull_const' else
                  'Detached FP32 RMS-normalized norm1 input with cue scaled by sqrt(model width).')
        return dict(site=rule, signal=dict(signal=rule, source=source, rms_epsilon=GATE_SIGNAL_EPS),
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'],
                    match_rule='soft_detach', detach_match=True, detach_key_direction=rule != 'pull_live',
                    key_offset=0 if rule == 'pull_prev' else 1, squared_norm_floor='head_dim / 64',
                    train_strength=1., eval_strength=.5,
                    definition='Use the shared soft_detach probabilities P over j<t and the same left cue. '
                               'Divide each rotated key by max(squared norm, head_dim/64). Take the P-weighted '
                               'sum of those keys at the configured offset, with zero beyond the last key. '
                               'Multiply by sqrt(head_dim), log(t+1) at absolute zero-based t, and the signed '
                               'head gate strength times tanh of its logit. Add to rotated Q in FP32 and cast '
                               'back before the single native causal SDPA. Use and cache original K and V. '
                               'Native K gradients remain live in SDPA. FFN routing and inputs are native.')
    if rule in SEPARATE_GATES:
        settings = reuse_gate_settings(dict(cfg, reuse_gate='soft_detach'))
        equation = {
            'sep_dual': 'A + (alpha*C - beta*m*A)',
            'sep_add': 'A + alpha*C',
            'sep_scale': 'A - alpha*m*A',
            'sep_tied': 'A + ((alpha+beta)/2)*(C-m*A)',
            'sep_conf': 'A + (alpha*C - beta*m*A)',
            'sep_conf_full': 'A + (alpha*C - beta*m*A)',
        }[rule]
        settings['site'] = settings['signal']['signal'] = rule
        settings.update(forward_reference='soft_detach',
                        gate_width='2H' if rule in SEPARATE_DUAL_GATES else 'H',
                        eval_strength=.5 if rule == 'sep_conf_full' else .25,
                        definition='Use the soft_detach causal P, m=sum(P), left cue and successor values. '
                                   'Detach the FP32 RMS-normalized norm1 features and the cue. Append the cue '
                                   'scaled by sqrt(D). A is native SDPA and C is P @ successor V. Compute '
                                   'alpha and, when present, beta as strength times tanh of the affine logits. '
                                   f'Combine in FP32 as {equation} and cast to the native dtype. FFN is native.')
        if rule == 'sep_scale':
            settings['definition'] += ' Skip the weighted value product.'
        if rule in SEPARATE_CONF_GATES:
            settings['relation'] = ('Add independent zero-initialized weights times sqrt(head_dim)*cos(A,C) '
                                    'to each head of both pre-tanh gates. Use detached FP32 operands, '
                                    'cosine epsilon 1e-6 and relation zero at zero real match mass.')
        return settings
    if rule in SOFT_WRITE_GATES:
        settings = reuse_gate_settings(dict(cfg, reuse_gate='soft_detach'))
        settings['site'] = settings['signal']['signal'] = rule
        settings.update(forward_reference='soft_detach',
                        detach_value_bank=rule in ('soft_no_bank', 'soft_forward'),
                        detach_attention_in_correction=rule in ('soft_no_scale', 'soft_forward'))
        settings['definition'] += (' Apply the configured stops only to the value bank and the A inside '
                                   'the correction. The outer A and the learned alpha retain their gradients.')
        return settings
    if rule in SOFT_READ_GATES:
        source = ('Zero features and zero cue. Only the per-head biases affect the gate.' if rule == 'soft_bias' else
                  'Detached FP32 RMS-normalized norm1 input with cue scaled by sqrt(model width).')
        return dict(site=rule, signal=dict(signal=rule, source=source, rms_epsilon=GATE_SIGNAL_EPS),
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'],
                    left_score=0. if rule == 'soft_plain' else 4.,
                    gate_cue='zero' if rule in ('soft_plain', 'soft_bias', 'soft_blind') else 'sum(P*L)',
                    detach_match=rule == 'soft_detach', value_offset=0 if rule == 'soft_align' else 1,
                    train_strength=.5, eval_strength=.5 if rule == 'soft_full' else .25,
                    definition='Normalize visible token embeddings to unit length in FP32. For predecessors j<t, '
                               'C compares positions t and j, and L compares their left neighbors with zero at '
                               'missing boundaries. Score 16*C + left_score*L - 11 and include a zero-logit null '
                               'slot in the softmax. P contains the real-slot weights shared by all layers. '
                               'Add alpha*(P @ shifted V - sum(P)*A) to native SDPA A in FP32 before casting back. '
                               'Alpha is strength times tanh of the head gate. The value offset is applied to j. '
                               'The cue retains match gradients when used. FFN routing and inputs are native.')
    if cfg['reuse_gate'] in ALL_RECALL_GATES:
        rule = cfg['reuse_gate']
        position = ('Previous position, clamped to zero.' if rule in ('rec_lag', 'rec_wrong') else
                    'Position immediately after the most recent earlier occurrence of the current token.')
        if rule in ALL_READ_GATES:
            source = ('Zero features with independent head biases.' if rule == 'rec_bias' else
                      'Detached FP32 RMS-normalized norm1 input.')
            definition = ('After native SDPA, add alpha times the difference between recalled native V and '
                          'the attention read before the output projection. Alpha is 0.5 times tanh of the gate. '
                          'Rec_tied shares the mean alpha across heads. FFN routing and inputs are native.')
        else:
            source = 'Detached FP32 RMS-normalized norm2 input.'
            definition = ('Use one detached RMS-normalized token embedding z at the recalled position across layers. '
                          'Each expert has its own alpha, 0.5 times tanh of the gate. Add alpha times Rz to the '
                          'native scores. Rec_weight selects with native scores. Rec_input selects and weights '
                          'with native scores. Send x plus alpha times z to each selected expert. Balance uses '
                          'actual loads and native router probabilities.')
        signal = dict(signal=rule, source=source, rms_epsilon=GATE_SIGNAL_EPS)
        if rule in CONTEXT_READ_GATES:
            signal['cue'] = dict(
                eligible='A prior occurrence exists, its position j is at least 1, and the current position t is at least 2.',
                match={
                    'rec_match': 'Compare token IDs at j-1 and t-1.',
                    'rec_placebo': 'Compare token IDs at j-1 and t-2.',
                    'rec_present': 'Use every eligible position.',
                }[rule],
                scale='Append the Boolean cue times sqrt(model width) to the RMS-normalized features. '
                      'Ineligible positions have cue zero.')
        return dict(site=rule, signal=signal, position=position,
                    condition='The current token has a strictly earlier occurrence in its row.',
                    definition=definition, initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'])
    if cfg['reuse_gate'] in PART_GATES:
        rule = cfg['reuse_gate']
        source = ('Sum and difference of the two detached RMS-normalized input halves, scaled by 1/sqrt(2).'
                  if rule == 'part_cross' else 'Two halves of the detached RMS-normalized input.')
        return dict(site='ffn', adapter_lr=cfg['adapter_lr'],
                    signal=dict(signal=rule, source=source, rms_epsilon=GATE_SIGNAL_EPS),
                    selection='Native Top-2 in both groups.' if rule == 'part_weight' else 'Top-2 of corrected scores.',
                    definition='Each group scores four experts with its gate weight half and the shared bias. '
                               'Add 0.5 times tanh of the gate logits to native router scores. '
                               'Tied averages the two shifts before adding them. Each group normalizes its '
                               'selected scores separately. Expert halves share the full FFN input. '
                               'Balance uses group-averaged actual loads and native router probabilities.')
    if cfg['reuse_gate'] in CONTEXT_FFN_GATES:
        rule = cfg['reuse_gate']
        return dict(site='ffn', adapter_lr=cfg['adapter_lr'],
                    signal=dict(signal=rule, source='Detached FP32 RMS-normalized norm2 output.',
                                rms_epsilon=GATE_SIGNAL_EPS),
                    delay=2 if rule == 'ctx_lag' else 1,
                    alpha='Mean of the four gate outputs.' if rule == 'ctx_share' else 'One gate output per expert.',
                    selection='Native scores.' if rule in ('ctx_weight', 'ctx_input') else 'Contextual scores.',
                    mixture='Native scores.' if rule == 'ctx_input' else 'Contextual scores.',
                    expert_input='Current input.' if rule == 'ctx_gate' else 'Current input plus alpha times delayed input.',
                    definition='Alpha is 0.5 times tanh of the zero-initialized linear gate. '
                               'Contextual scores add alpha times delayed native scores. '
                               'Delayed inputs and scores are zero before the document starts. '
                               'Balance uses actual dispatch loads and native router probabilities.')
    site = cfg['reuse_gate']
    if site in HISTORY_FFN_GATES:
        if site == 'hist_lag':
            condition = ('The previous input token occurs before its own position in the same sequence. '
                         'Position zero is inactive.')
        elif site == 'hist_all':
            condition = 'Every input position is active.'
        else:
            condition = 'The current input token occurs at a strictly earlier position in the same sequence.'
        signal = (dict(signal='constant', definition='A zero vector at each position. Only bias affects the gate.')
                  if site == 'hist_static' else
                  dict(signal='norm2', definition='Detached current FFN input, normalized by FP32 RMS with epsilon 1e-6.'))
        selection = ('Select native Top-2 using r.' if site == 'hist_weight' else
                     'Select Top-2 using the corrected scores.')
        definition = ('At active positions add 0.5*tanh(linear(f)) to native router logits r in FP32. '
                      + selection + ' Compute the selected mixture using corrected scores. Dispatch the two '
                      'selected experts in one pass. Loads count actual selections and the balance term uses '
                      'native full-router probabilities. The prefix condition is shared across layers. '
                      'Cached decoding computes it from cached token IDs and the current input.')
        return dict(site=site, signal=signal, definition=definition, condition=condition,
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'])
    if site in CHOICE_GATES:
        source = {
            'choose_cross': 'Multiply the detached RMS-normalized layer-entry residual and projected attention output channelwise, then RMS-normalize the product.',
            'choose_input': 'Detach and RMS-normalize the native norm2 FFN input.',
            'choose_static': 'Use a constant vector of ones.',
            'choose_noise': 'Use a constant vector of ones and multiply all gate scores by zero. Keep the gate in the gradient graph.',
        }[site]
        definition = ('Keep the native primary i and native Top-2 mixture weights. Let j be the native partner '
                      'and k the highest-scoring expert outside native Top-2. Allow a swap when the native partner '
                      'weight is at least 0.1 and r_j - r_k is at most 0.5. Compute s = 0.5*tanh(linear(f)) '
                      'and diff = detach(r_k - r_j) + s_k - s_j. Training draws one uniform value per position '
                      'and swaps eligible partners with probability sigmoid(diff / 0.30). Evaluation swaps eligible '
                      'partners only when diff > 0. Inputs and gate scores use FP32, with RMS epsilon 1e-6. '
                      'Dispatch only the resulting pair once. Loads count actual selections and balance uses '
                      'native full-router probabilities. In training, let logq be the log probability of the '
                      'sampled action. Add (-b, b) to the mixture weights with '
                      'b = eligible * detach(p_partner) * (logq - detach(logq)). This local first-order '
                      'gradient uses the observed expert outputs.')
        return dict(site=site, signal=dict(signal=site, definition=source), definition=definition,
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'])
    if site in SUPPLY_GATES:
        if site == 'supply_static':
            source = 'A constant vector of ones at each position.'
        elif site == 'supply_self':
            source = 'Detached current attention output after O projection, normalized by FP32 RMS with epsilon 1e-6.'
        else:
            source = 'Detached layer-entry residual, normalized by FP32 RMS with epsilon 1e-6.'
        direction = ('the native FFN input after norm2' if site == 'supply_mix' else
                     'the current attention output after O projection')
        offset = ('Send x + m*u to both slots.' if site == 'supply_shared' else
                  'Send x + (s_e - m)*u to each selected expert, preserving the native weighted input mean.')
        definition = ('Let x be the native FFN input. Compute four FP32 scores s = 0.5*tanh(linear(f)). '
                      'Take the two native Top-2 scores from s and form m as their mean weighted by detached '
                      f'native mixture probabilities. The direction u is {direction}, normalized by FP32 RMS '
                      'with epsilon 1e-6 and with gradients. ' + offset + ' Cast the resulting inputs to the '
                      'native FFN input dtype and dispatch both slots in one pass. Native Top-2, output weights, '
                      'loads and balance loss retain their original definitions.')
        return dict(site=site, signal=dict(signal=site, definition=source), definition=definition,
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'])
    if site in VECTOR_GATES:
        source = {
            'ffmix_value': 'Each selected expert output, detached and normalized by FP32 RMS with epsilon 1e-6.',
            'ffmix_input': 'The detached current norm2 input to the FFN, normalized by FP32 RMS with epsilon 1e-6 and shared by both slots.',
            'ffmix_scalar': 'Each selected expert output, detached and normalized by FP32 RMS with epsilon 1e-6.',
            'ffmix_bias': 'A constant vector of ones in both slots.',
        }[site]
        correction = ('Sum W*f over channels, divide by sqrt(dim), add b and apply 0.5*tanh. '
                      'Share the resulting correction across channels.' if site == 'ffmix_scalar' else
                      'Apply 0.5*tanh(W*f + b) separately to each channel, broadcasting b over channels.')
        definition = ('Dispatch native Top-2 once in primary-first order and read the two selected gate rows. '
                      + correction + ' Add the corrections to the native selected logits and apply FP32 '
                      'softmax over the two slots for each channel. Mix the selected outputs in their activation '
                      'dtype. Selection, loads and balance loss use the native router scores.')
        return dict(site=site, signal=dict(signal=site, definition=source), definition=definition,
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'])
    if site in PRIMARY_EXPERT_GATES:
        source = {
            'read': 'Detached current output of the primary expert, normalized in FP32 by RMS with epsilon 1e-6.',
            'input': 'Detached current FFN input, normalized in FP32 by RMS with epsilon 1e-6.',
            'id': 'Primary expert one-hot, zero-padded to model width and scaled by the square root of that width.',
        }[site.rsplit('_', 1)[1]]
        selection = ('Keep the highest scoring expert in the native unsorted Top-2 set. Add '
                     '0.5*tanh(gate logits) to the other scores and choose the highest scoring partner.'
                     if site in (*PAIR_REUSE_GATES, *RELATIVE_PAIR_REUSE_GATES) else
                     'Keep the native unsorted Top-2 members and order. Take the highest scoring member as '
                     'primary and add 0.5*tanh(gate logits) to every non-primary score.')
        if site in RELATIVE_REUSE_GATES:
            selection += (' For each non-primary expert subtract the change in logsumexp over the non-primary '
                          'scores before selection and weighting. Compute the change in FP32 with detached '
                          'native scores and live gate shifts. The final scores retain native router gradients.')
        execution = (' Compute only the primary and partner expert outputs once per position.'
                     if cfg.get('ffn_execution') == 'selected' else
                     ' Compute all four expert outputs once per position with dense matrix products.')
        return dict(site=site, signal=dict(signal=site, definition=source),
                    definition=selection + ' Use the corrected scores for the selected softmax and balance '
                               'probabilities, and count actual selections for loads. Train and deploy the same '
                               'route.' + execution,
                    initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'])
    if site in HISTORY_QUERY_GATES:
        condition = {
            'query_seen': 'The current input token occurs at a strictly earlier position in the same sequence.',
            'query_lag': 'The previous input token occurs before its own position in the same sequence. Position zero is inactive.',
        }['query_seen' if site == 'query_seen_bias' else site]
        signal = (dict(signal='constant', definition='Same-width zero input at every position and layer. Only bias affects the gate.')
                  if site == 'query_seen_bias' else
                  dict(signal='norm1', definition='Detached current norm1 at each position.'))
        return dict(site=site, signal=signal,
                    definition='Multiply rotated queries by 1 + 0.5*tanh(gate logits) per head before causal '
                               'attention where the prefix condition holds. Use gain one elsewhere.',
                    condition=condition, initialization='Zero weight and bias', adapter_lr=cfg['adapter_lr'])
    if site in ('query', 'key'):
        definition = (f'Multiply rotated {site} vectors by 1 + 0.5*tanh(gate logits), '
                      'once per head and position before causal attention.')
    else:
        definition = {
            'ffn': 'Add 0.5*tanh(gate logits) to native expert scores before Top-2 and both softmaxes.',
            'ffn_proxy': 'Use the E20 biased Top-2 forward and its original balance-loss gradient. In backward, '
                         'the LM gradient to the added gate uses a softmax over all router scores with the '
                         'native scores detached. The proxy uses the already computed expert outputs. '
                         'Native LM gradients use the factual Top-2 weights and deployment uses biased Top-2.',
            'ffn_gain': 'Use native expert scores, Top-2 weights, loads and balance loss. Multiply each selected '
                        'expert weight by 1 + 0.5*tanh(gate logits) after normalization in training and deployment.',
        }[site]
    signal = cfg.get('gate_signal', 'norm1')
    source = {'norm1': 'Detached current norm1 at each position.',
              'constant': 'Same-width zero input at every position and layer. Only bias affects the gate.'}
    signal_record = (gate_signal_settings(cfg) if signal in GATE_SIGNALS else
                     dict(signal=signal, definition=source[signal]))
    return dict(site=site, signal=signal_record, definition=definition, initialization='Zero weight and bias',
                adapter_lr=cfg['adapter_lr'])


def ffn_velocity_settings(cfg):
    return dict(method=cfg['ffn_velocity'], warmup_step=1, first_teacher_step=2, last_teacher_step=cfg['mix'],
                sample_stride=e66_velocity.STRIDE, turn=e66_velocity.TURN,
                definition='Through the mix boundary, save the current W2 and its AdamW zero-data-gradient shadow. '
                           'From step two, score the selected historical W2 matrix using the negative dot product '
                           'of its local output on current norm2 inputs and the factual FFN output gradient from '
                           'CE plus balance. Fresh uses actual minus shadow. Compare alternative experts in '
                           'adjacent document pairs matched by primary expert and input vocabulary class. '
                           'Groups 0 and 1 are common. Rotate only each native router gradient before global '
                           'clipping and preserve its Frobenius norm.',
                accounting='Warmup captures the factual output gradient and computes the AdamW shadow. Later mix '
                           'steps also execute two FP32 expert products for all four experts at every sampled '
                           'position and one router gradient product per layer. Sampled counts positions across '
                           'layers before matching. Review metrics are blank with activity disabled. '
                           'E66 adds no parameters or deployment matrix work.')


def focus_settings(cfg, *, dim, heads):
    spec = cfg['focus']
    rule = spec['gate']
    width = dim // heads
    start = spec['head'] * width
    names = e76_focus.TRAINABLE_COEFFICIENTS[rule]
    initial = {name: value.tolist() for name, value in e76_focus.initial_coefficients(rule, dim).items()}
    record = dict(spec, output_rows=[start, start + width], adapter_lr=cfg['adapter_lr'],
                optimizer_steps=cfg['mix'] + cfg['review'],
                **e76_focus.parameter_counts(rule, dim, width, part=spec.get('part')),
                gate_seed=e76_focus.GATE_SEED, random_weight_std=1. / math.sqrt(dim),
                trainable_coefficients=list(names), initial_coefficients=initial,
                fixed_coefficients={name: value for name, value in initial.items() if name not in names},
                definition='A zero-initialized bias-free projection of live norm1 produces dq0, dk0, dq1, dk1. '
                           'Use g=sigmoid(z@w+(2*mass-1)*u+cue*v+b) in FP32 on detached norm1 and existing '
                           'soft_detach features. Add the scale-weighted blend of both branches to Q and K '
                           'at each position before RoPE. Cache each corrected rotated K once. Use the factual '
                           'objective and the existing optimizer clock of the selected adapter layer.')
    if rule == 'query':
        record.pop('gate_seed')
        record.pop('random_weight_std')
        record.update(
            definition='Use the existing pre-RoPE corrections from two branches of a zero-initialized '
                       'bias-free projection of live norm1. In FP32, K uses sigmoid(2*(2*m-1)) and Q uses '
                       'sigmoid(2*(2*m-1)+gain*m*s). m and cue are the soft_detach mass and left cue. '
                       'The score s is detach(norm1)@w+b+sqrt(dim)*v*detach(cue). Cache corrected rotated K '
                       'once. Training and evaluation use the same prefix-only gates.',
            auxiliary_coefficient=QUERY_COEFFICIENT if spec['teacher'] != 'ce' else 0.,
            auxiliary_steps=cfg['mix'] if spec['teacher'] != 'ce' else 0,
            auxiliary_definition='Echo uses echo_mask on factual training labels. Shuffle rolls only that '
                                 'mask by one document. Take the mean of detached m times BCEWithLogits '
                                 'over all mix positions. The auxiliary gradient updates w, v and b. '
                                 'Trace sums record positive targets, m and m times the target. '
                                 'All auxiliary fields are zero on updates without the auxiliary objective.')
    elif 'part' in spec:
        part = spec['part']
        site = 'before RoPE' if part in ('q', 'k') else 'after the native value projection'
        gate = 'sigmoid(2*(2*m-1))' if rule == 'fixed' else '0.5'
        record.update(
            projection_out_features=2 * width,
            definition='A zero-initialized bias-free projection of live norm1 produces two head-width '
                       f'deltas. Use g={gate} in FP32 with detached soft_detach mass m. Add '
                       f'scale*((1-g)*delta0+g*delta1) to the selected {part.upper()} head {site}. '
                       'Native attention and soft retrieval use the same value bank. Cache the resulting '
                       'K and V at each new position once. Use the factual objective and selected adapter '
                       'layer optimizer clock.')
    if 'writer' in spec:
        record.update(writer_steps=cfg['mix'], writer_matrix_products=3,
                      writer_definition='Mix only. After one factual backward, sum the two Q output adjoints '
                                        'and form a centered write per half from the same-position gate '
                                        'deviations. Score each token with the opposite half write. Within '
                                        'each half and position, align assigns larger gates to larger scores '
                                        'and anti reverses scores. Stable ties retain original gate order. '
                                        'Shift rolls the gates by one document within each half. Same keeps '
                                        'the original gates. Subtract the FP32 difference product from the '
                                        'first raw Q gradient and add it to the second. The existing adapter '
                                        'clip can alter the scale of other adapter updates. Review and '
                                        'deployment use the factual path.')
    return record


def query_teacher(cfg):
    if 'focus' in cfg and cfg['focus']['gate'] == 'query':
        return cfg['focus']['teacher']
    return None


def validate_config(cfg):
    if 'query_basis' in cfg:
        assert cfg['query_basis'] in e95_signed.METHODS
        required = dict(lm='e70a2', corpus='dclm_e2e', mode='continuous', reuse_gate='soft_detach',
                        ffn_execution='selected', row_source='input', row_scope='all', row_scale=4.,
                        v_scale=.5, mix_credit='policy_frequency', mix_extra=.05, mix=1024, review=64,
                        focus=dict(layer=4, head=3, scale=.125, gate='query', gain=3, teacher='ce'))
        assert required.keys() <= cfg.keys() and all(cfg[key] == value for key, value in required.items())
        assert cfg.keys() <= FIELDS | required.keys() | {'query_basis', 'qk_scale'}
        cfg = {key: value for key, value in cfg.items() if key != 'query_basis'}
    if 'detail_write' in cfg:
        required = dict(lm='e70a2', corpus='dclm_e2e', ffn_execution='selected', row_source='input',
                        row_scope='all', row_scale=4., v_scale=.5, mix_credit='policy_frequency',
                        mix_extra=.05, mix=1024, review=64)
        allowed = {'detail_write'}
        if 'focus' in cfg:
            assert cfg['detail_write'] in e94_detail.METHODS
            required.update(mode='continuous', reuse_gate='soft_detach',
                            focus=dict(layer=4, head=3, scale=.125, gate='query', gain=3, teacher='ce'))
            allowed.add('qk_scale')
        else:
            assert cfg['detail_write'] == 'pc'
            if cfg['mode'] == 'standard':
                required['adapter_lr'] = 0.
            else:
                assert cfg['mode'] == 'continuous' and cfg['reuse_gate'] in ('rec_match_half', 'soft_detach')
                required['adapter_lr'] = .0006
                allowed.add('reuse_gate')
        assert required.keys() <= cfg.keys() and all(cfg[key] == value for key, value in required.items())
        assert cfg.keys() <= FIELDS | required.keys() | allowed
        cfg = {key: value for key, value in cfg.items() if key != 'detail_write'}
    if 'q_fallback' in cfg:
        assert cfg['q_fallback'] in e93_fallback.METHODS
        required = dict(lm='e70a2', corpus='dclm_e2e', mode='continuous', reuse_gate='soft_detach',
                        ffn_execution='selected', row_source='input', row_scope='all', row_scale=4.,
                        v_scale=.5, mix_credit='policy_frequency', mix_extra=.05,
                        focus=dict(layer=4, head=3, scale=.125, gate='query', gain=3, teacher='ce'))
        assert required.keys() <= cfg.keys() and all(cfg[key] == value for key, value in required.items())
        assert cfg.keys() <= FIELDS | required.keys() | {'q_fallback', 'qk_scale'}
        cfg = {key: value for key, value in cfg.items() if key != 'q_fallback'}
    if 'credit_path' in cfg:
        assert cfg['credit_path'] in e89_credit.PATHS
        assert cfg.get('mix_credit') == 'policy_frequency' and 'ffn_split' not in cfg
        cfg = {key: value for key, value in cfg.items() if key != 'credit_path'}
    if 'ffn_split' in cfg:
        assert cfg['ffn_split'] in e86_split.METHODS
        assert cfg.get('corpus') == 'dclm_e2e' and cfg.get('mix_credit') == 'policy_frequency'
        assert 'focus' in cfg
        cfg = {key: value for key, value in cfg.items() if key != 'ffn_split'}
    policy = cfg.get('mix_credit') in e82_policy.METHODS
    focus_rows = 'focus' in cfg and bool(cfg.keys() & set(ROW_OPTIONS))
    if policy or focus_rows:
        allowed = FIELDS | PROJECTION_SCALES | {'focus', 'ffn_execution', 'reuse_gate', *ROW_OPTIONS}
        if policy:
            allowed |= {'mix_credit', 'mix_extra'}
            assert 'mix_extra' in cfg and cfg['mix_extra'] == e82_policy.COEFFICIENT
        assert cfg.keys() <= allowed
        assert cfg['lm'] in E70_SEEDS and cfg.get('ffn_execution') == 'selected'
        assert (cfg['mode'] == 'standard' and 'reuse_gate' not in cfg or
                cfg['mode'] == 'continuous' and cfg.get('reuse_gate') in ('soft_detach', 'rec_match_half'))
        assert cfg.get('v_scale') == .5 and cfg.get('qk_scale', 1.) == 1.
        assert tuple(cfg.get(key) for key in ROW_OPTIONS) == ('input', 'all', 4.)
        if 'focus' in cfg:
            assert cfg['focus'] == dict(layer=4, head=3, scale=.125, gate='query', gain=3, teacher='ce')
    if 'focus' in cfg:
        if not (policy or focus_rows):
            assert cfg.keys() <= FIELDS | PROJECTION_SCALES | {'focus', 'ffn_execution', 'reuse_gate'}
        assert cfg['lm'] in E70_SEEDS and cfg['mode'] == 'continuous'
        assert cfg.get('ffn_execution') == 'selected' and cfg.get('reuse_gate') == 'soft_detach'
        assert cfg.get('v_scale') == .5 and cfg.get('qk_scale', 1.) == 1.
        spec = cfg['focus']
        fields = {'layer', 'head', 'gate', 'scale'}
        assert type(spec) is dict and fields <= spec.keys()
        assert type(spec['layer']) is int and 0 <= spec['layer'] < 6
        assert type(spec['head']) is int and 0 <= spec['head'] < 4
        assert type(spec['gate']) is str and spec['gate'] in e76_focus.TRAINABLE_COEFFICIENTS
        writer_enabled = 'writer' in spec
        if 'part' in spec:
            assert spec.keys() == fields | {'part'}
            assert spec['gate'] in ('fixed', 'shared') and spec['part'] in ('q', 'k', 'v')
        elif spec['gate'] == 'query':
            expected = fields | {'teacher', 'gain'}
            if writer_enabled:
                expected.add('writer')
            assert spec.keys() == expected
            assert type(spec['teacher']) is str and spec['teacher'] in QUERY_TEACHERS
            if writer_enabled:
                assert spec['teacher'] == 'ce' and spec['writer'] in e81_write.METHODS
            assert type(spec['gain']) in (int, float) and spec['gain'] in (1, 3)
        else:
            assert spec.keys() == fields
        scale = spec['scale']
        assert type(scale) in (int, float) and 0. < scale <= 1.
        cfg = {key: value for key, value in cfg.items() if key != 'focus'}
    if 'head_write' in cfg:
        assert cfg.keys() <= FIELDS | PROJECTION_SCALES | {'head_write', 'ffn_execution', 'reuse_gate'}
        assert cfg['lm'] in E70_SEEDS and cfg.get('ffn_execution') == 'selected'
        assert (cfg['mode'] == 'standard' and 'reuse_gate' not in cfg or
                cfg['mode'] == 'continuous' and cfg.get('reuse_gate') in ('soft_detach', 'rec_match_half'))
        spec = cfg['head_write']
        assert type(spec) is dict and spec.keys() == {'layer', 'head', 'part', 'scale', 'phase'}
        assert type(spec['layer']) is int and 0 <= spec['layer'] < 6
        assert type(spec['head']) is int and 0 <= spec['head'] < 4
        assert spec['part'] in ('q', 'k', 'qk') and spec['phase'] in ('mix', 'review', 'both')
        scale = spec['scale']
        assert type(scale) in (int, float) and math.isfinite(scale) and scale >= 0.
        cfg = {key: value for key, value in cfg.items() if key != 'head_write'}
    if 'ffn_velocity' in cfg:
        assert cfg['ffn_velocity'] in e66_velocity.METHODS
        assert cfg['corpus'] == 'dclm_e2e' and cfg['batch'] == e66_velocity.BATCH
        assert cfg.get('ffn_execution') == 'selected'
        assert cfg.keys() <= FIELDS | PROJECTION_SCALES | {'ffn_execution', 'ffn_velocity', 'reuse_gate'}
        if cfg['mode'] == 'standard':
            assert 'reuse_gate' not in cfg
        else:
            assert cfg['mode'] == 'continuous' and cfg.get('reuse_gate') in ('soft_detach', 'rec_match_half')
    if cfg.get('reuse_gate') in PART_GATES:
        assert cfg['mode'] == 'continuous' and cfg.get('ffn_execution') == 'selected'
        assert 'gate_signal' not in cfg and 'router_credit' not in cfg
        # Apply the shared continuous selected-FFN gate constraints.
        cfg = dict(cfg, reuse_gate='hist_pair')
    if cfg.get('reuse_gate') in CONTEXT_FFN_GATES:
        assert cfg['mode'] == 'continuous' and cfg.get('ffn_execution') == 'selected'
        assert 'gate_signal' not in cfg and 'router_credit' not in cfg
        # Apply the shared continuous selected-FFN gate constraints.
        cfg = dict(cfg, reuse_gate='hist_pair')
    if 'router_credit' in cfg:
        assert cfg['router_credit'] in ROUTER_CREDIT_METHODS
        assert cfg['mode'] == 'continuous' and cfg.get('ffn_execution') == 'selected'
        assert cfg.get('reuse_gate') in ('hist_pair', 'hist_weight', 'hist_all')
        assert cfg.get('mix_credit') == 'first_tail' and 'review_credit' not in cfg
        cfg = {key: value for key, value in cfg.items() if key != 'router_credit'}
    optional = ({'advantage_scale', 'path_grad', 'gain_side', 'path_only', 'residual_rank', 'mass_rule', 'gate_signal',
                 'reuse_gate', 'ffn_execution', 'ffn_write', 'ffn_velocity', *ROW_OPTIONS} | PROJECTION_SCALES | CREDIT_OPTIONS)
    assert cfg.keys() - (optional | TRANSFER_OPTIONS | TASK_OPTIONS | {'write_method', 'ffn_context', 'exclude_query'}) == FIELDS
    if 'ffn_write' in cfg:
        assert cfg['ffn_write'] in e51_write.METHODS
        assert cfg.get('ffn_execution') == 'selected'
        assert e51_write.supports(cfg['mode'], cfg.get('reuse_gate'))
    if 'ffn_execution' in cfg:
        assert cfg['ffn_execution'] == 'selected'
        assert cfg['mode'] == 'standard' or cfg.get('reuse_gate') in (*PRIMARY_EXPERT_GATES, *VECTOR_GATES,
                                                                     *SUPPLY_GATES, *CHOICE_GATES, *HISTORY_FFN_GATES,
                                                                     *ALL_RECALL_GATES, *MASS_GATES, *FEATURE_GATES,
                                                                     *COMPLEMENT_GATES, *ACTIVE_GATES)
    if cfg.keys() & set(ROW_OPTIONS):
        assert cfg.keys() >= set(ROW_OPTIONS)
        assert cfg['row_source'] in ROW_TABLES and cfg['row_scope'] in ('tail', 'all')
        scale = cfg['row_scale']
        assert type(scale) in (int, float) and math.isfinite(scale) and scale > 0.
    if 'reuse_gate' in cfg:
        assert cfg['reuse_gate'] in REUSE_GATES and cfg['mode'] == 'continuous'
        assert cfg['reuse_gate'] != 'sep_conf_full', 'Use sep_conf_full as an evaluation override on a loaded sep_conf model'
        assert cfg.keys() <= (FIELDS | PROJECTION_SCALES | CREDIT_OPTIONS |
                              {'reuse_gate', 'gate_signal', 'ffn_execution', 'ffn_write', 'ffn_velocity', *ROW_OPTIONS})
        if cfg['reuse_gate'] in DEMAND_GATES:
            assert cfg.get('ffn_execution') == 'selected'
            assert cfg.keys() <= FIELDS | PROJECTION_SCALES | {'reuse_gate', 'ffn_execution'}
        elif cfg['reuse_gate'] in EVIDENCE_FFN_GATES:
            assert cfg.get('ffn_execution') == 'selected'
            assert cfg.keys() <= FIELDS | {'reuse_gate', 'ffn_execution', 'v_scale'}
        elif cfg['reuse_gate'] in (*ACTIVE_GATES, *KEY_STEER_GATES, *SCORE_GATES):
            assert cfg.get('ffn_execution') == 'selected' and not cfg.keys() & {'gate_signal', 'ffn_write'}
        elif cfg['reuse_gate'] in (*ALL_RECALL_GATES, *MASS_GATES):
            assert cfg.get('ffn_execution') == 'selected' and 'gate_signal' not in cfg
        elif cfg['reuse_gate'] in (*FEATURE_GATES, *COMPLEMENT_GATES):
            assert cfg.get('ffn_execution') == 'selected' and 'gate_signal' not in cfg
        elif cfg['reuse_gate'] in (*VECTOR_GATES, *SUPPLY_GATES, *CHOICE_GATES, *HISTORY_FFN_GATES):
            assert cfg.get('ffn_execution') == 'selected' and cfg.get('gate_signal') is None
        elif 'gate_signal' in cfg:
            assert cfg['reuse_gate'] not in (*PRIMARY_EXPERT_GATES, *HISTORY_QUERY_GATES)
            assert cfg['gate_signal'] in (*GATE_SIGNALS, 'constant')
    elif 'gate_signal' in cfg:
        assert cfg['gate_signal'] in GATE_SIGNALS
        assert cfg.get('residual_rank') == 4 and cfg.get('gain_side') in ('query', 'key')
        assert not cfg.keys() & {'ffn_context', 'mass_rule'}
    if 'mass_rule' in cfg:
        assert cfg['mass_rule'] in e16_nested.NESTED_MODES
        assert cfg.get('residual_rank') == 4 and cfg.get('gain_side') == 'key'
        assert not cfg.keys() & (PROJECTION_SCALES | CREDIT_OPTIONS | TRANSFER_OPTIONS | TASK_OPTIONS |
                                 {'advantage_scale', 'write_method', 'ffn_context', 'exclude_query'})
    if 'exclude_query' in cfg:
        assert cfg['exclude_query'] in QUERY_EXCLUSION_MODES
        assert cfg.get('residual_rank') == 4 and cfg.get('gain_side') == 'query'
        assert not cfg.keys() & (CREDIT_OPTIONS | TRANSFER_OPTIONS | TASK_OPTIONS | {'write_method', 'ffn_context'})
    if 'ffn_context' in cfg:
        assert cfg['ffn_context'] in FFN_CONTEXT_MODES
        assert 'residual_rank' in cfg and cfg.get('gain_side') == 'query'
        assert cfg['mode'] == 'continuous' or (cfg['mode'] == 'split' and cfg.get('path_only') is True)
        assert not cfg.keys() & (CREDIT_OPTIONS | TRANSFER_OPTIONS | TASK_OPTIONS | {'write_method'})
    if 'write_method' in cfg:
        assert cfg['write_method'] in ('first', 'random')
        assert 'residual_rank' in cfg and cfg.get('gain_side') == 'query'
        assert cfg['mode'] == 'continuous' or (cfg['mode'] == 'split' and cfg.get('path_only') is True)
        assert not cfg.keys() & (CREDIT_OPTIONS | TRANSFER_OPTIONS | TASK_OPTIONS)
    if cfg.keys() & TASK_OPTIONS:
        assert TASK_OPTIONS <= cfg.keys() and not cfg.keys() & (CREDIT_OPTIONS | TRANSFER_OPTIONS)
        assert 'residual_rank' in cfg and cfg.get('gain_side') == 'query'
        assert cfg['mode'] == 'continuous' or (cfg['mode'] == 'split' and cfg.get('path_only') is True)
        assert cfg['task_method'] in ('aligned', 'shuffle')
        coefficient = cfg['task_coefficient']
        assert type(coefficient) in (int, float) and math.isfinite(coefficient) and coefficient > 0.
    if cfg.keys() & TRANSFER_OPTIONS:
        assert TRANSFER_OPTIONS <= cfg.keys() and not cfg.keys() & CREDIT_OPTIONS
        assert 'residual_rank' in cfg and cfg['mode'] == 'split' and cfg.get('path_only') is True
        assert cfg.get('gain_side') == 'key', 'E7 transfer requires key residuals'
        assert cfg['transfer_method'] in ('current', 'last', 'shuffle')
        coefficient = cfg['transfer_coefficient']
        assert type(coefficient) in (int, float) and math.isfinite(coefficient) and coefficient > 0.
    if 'residual_rank' in cfg:
        rank = cfg['residual_rank']
        assert type(rank) is int and 1 <= rank <= 16
        assert cfg.get('gain_side') in RANK_GAIN_SIDES
        assert cfg['mode'] == 'continuous' or (cfg['mode'] == 'split' and cfg.get('path_only') is True)
        assert (cfg['public'], cfg['offset'], cfg['cut']) == (.25, 0., .95)
        if cfg['gain_side'] in CONTENT_GAIN_SIDES and cfg.keys() & CREDIT_OPTIONS:
            assert cfg.get('mix_credit') in FIRST_CREDIT_METHODS and 'review_credit' not in cfg
    if cfg.keys() & CREDIT_OPTIONS:
        assert cfg['mode'] != 'split' or cfg.get('path_only') is True
        assert ('mix_credit' in cfg) == ('mix_extra' in cfg)
        if 'mix_credit' in cfg:
            assert cfg['mix_credit'] in ('within_tail', 'raw_tail', *FIRST_CREDIT_METHODS,
                                         *ECHO_CREDIT_METHODS, *ECHO_ADJUST_METHODS, *e82_policy.METHODS)
            extra = cfg['mix_extra']
            assert type(extra) in (int, float) and math.isfinite(extra) and extra > 0.
            if cfg['mix_credit'] in (*ECHO_CREDIT_METHODS, *ECHO_ADJUST_METHODS):
                assert extra < 1.
            if cfg['mix_credit'] in ECHO_ADJUST_METHODS:
                assert 'review_credit' not in cfg
        if 'review_credit' in cfg:
            assert cfg['review_credit'] == 'within_common'
    if 'gain_side' in cfg and 'residual_rank' not in cfg:
        assert cfg['mode'] != 'standard' and cfg['gain_side'] in GAIN_SIDES
    if 'path_only' in cfg:
        assert cfg['path_only'] is True and cfg['mode'] == 'split' and cfg.get('path_grad') == 'ste'
        assert 'advantage_scale' not in cfg
    if cfg['mode'] == 'split' and cfg.get('gain_side', 'query') != 'query':
        assert 'path_only' in cfg
    for key in cfg.keys() & PROJECTION_SCALES:
        scale = cfg[key]
        assert type(scale) in (int, float) and math.isfinite(scale) and scale > 0.
    if 'path_grad' in cfg:
        assert cfg['mode'] == 'split' and cfg['path_grad'] in ('selected', 'ste')
    if 'advantage_scale' in cfg:
        assert cfg['mode'] == 'split'
        scale = cfg['advantage_scale']
        assert type(scale) in (int, float) and math.isfinite(scale) and scale > 0.
    lm = cfg['lm']
    assert Path(lm).name == lm and lm not in ('', '.', '..')
    assert cfg['mode'] in ('standard', 'continuous', 'split')
    assert cfg['batch'] == 16
    assert all(type(cfg[k]) is int for k in ('train_start', 'test_start', 'test_rows', 'mix', 'review', 'seed', 'stride'))
    assert min(cfg['test_rows'], cfg['mix'], cfg['review']) > 0 and 1 <= cfg['stride'] <= data.SPAN
    steps = cfg['eval_steps']
    assert all(type(step) is int for step in steps) and steps == sorted(set(steps))
    assert steps[0] == 0 and steps[-1] == cfg['mix'] + cfg['review'] and cfg['mix'] in steps
    assert all(math.isfinite(cfg[k]) for k in ('lr', 'adapter_lr', 'spread', 'offset', 'public', 'cut'))
    assert cfg['lr'] > 0 and cfg['spread'] >= 0 and cfg['adapter_lr'] >= 0
    if cfg['mode'] != 'standard':
        assert cfg['adapter_lr'] > 0
    if cfg['mode'] == 'split':
        assert .25 <= cfg['public'] < 1. and 0. < cfg['cut'] <= 1.
    validate_corpus(cfg)


def build_model(base, cfg):
    if 'ffn_velocity' in cfg:
        assert (base.experts, base.topk, base.span) == (e66_velocity.EXPERTS, 2, e66_velocity.SPAN)
    model = E1(base, cfg['mode'], **{key: cfg[key] for key in ('seed', 'spread', 'offset', 'public')},
               gain_side=cfg.get('gain_side', 'query'), residual_rank=cfg.get('residual_rank'),
               ffn_context=cfg.get('ffn_context'), exclude_query=cfg.get('exclude_query'), mass_rule=cfg.get('mass_rule'),
               gate_signal=cfg.get('gate_signal'), reuse_gate=cfg.get('reuse_gate'),
               ffn_execution=cfg.get('ffn_execution'))
    if 'focus' in cfg:
        spec = cfg['focus']
        gate = model.adapters[spec['layer']]
        gate.focus = e76_focus.FocusQK(gate.weight, base.dim, base.head_dim, spec)
        if 'query_basis' in cfg:
            gate.focus.query_basis = cfg['query_basis']
        if 'q_fallback' in cfg:
            gate.focus.fallback = e93_fallback.QueryFallback(gate.weight, base.dim, cfg['q_fallback'], cfg['mix'])
    if 'ffn_split' in cfg:
        gate = model.adapters[e86_split.LAYER]
        gate.split = e86_split.ConditionalSplit(gate.weight, base.dim, base.experts, cfg['ffn_split'], cfg['mix'])
    if 'detail_write' in cfg:
        model.detail_axes, model.detail_receipt = e94_detail.initialize(base)
    return model


def probe_selection(step, depth, length, stride, device):
    cycle, layer = divmod(step - 1, depth)
    offset = cycle % stride
    return layer, offset, torch.arange(offset, length, stride, device=device)


def adapter_optimizer(model, lr):
    if model.mode == 'standard':
        return None
    groups = [dict(params=list(model.adapter_parameters(i)), layer=i) for i in range(model.base.depth)]
    return torch.optim.AdamW(groups, lr=lr, betas=(.9, .95), weight_decay=0., foreach=False)


def masked_ce(logits, labels, keep):
    labels = labels.masked_fill(~keep, -100)
    return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)


def router_credit_settings(cfg):
    method = cfg['router_credit']
    within = 'LM loss minus gold frequency-group NLL, retaining the configured mix credit.'
    objective = {
        'within': within,
        'mass': 'Gold frequency-group NLL.',
        'lm': 'LM loss, retaining the configured mix credit.',
        'first': 'Within-tail NLL for first-tail targets, with unit coefficient.',
    }[method]
    return dict(method=method, mix=objective, review=within if method == 'first' else objective,
                denominator='All valid targets in the update.',
                classes='Vocabulary groups 0 and 1 are common. Groups 2 and above form tail.',
                gradients='Replace only the attached router gate gradients before clipping. '
                          'The adapter VJP excludes auxiliary balance. The base receives the full objective.')


def credit_settings(cfg):
    return {key: cfg[key] for key in sorted(cfg.keys() & CREDIT_OPTIONS)}


def echo_credit_definition(method):
    definition = ('Mix only. Mark query t when a same-row input pair x[j], x[j+1] equals x[t], y[t] '
                  'for some j < t. Read both history tokens from x. Overlap is allowed. ')
    if method == 'echo_roll':
        definition += 'Roll the match mask by +1 along the batch axis at fixed offsets before applying keep. '
    return (definition + 'Intersect the resulting mask with supervised positions. Let N be the supervised count, '
            'D the selected supervised count, R the sum of selected full-vocabulary CE divided by N, and L0 '
            'the native mean CE. With c=mix_extra, train with L0+c*credit_raw, where credit_raw is '
            '(L0*D/N-R)/(1-c*D/N). At D=0 or D=N use native CE directly and record zero raw. '
            'Review uses its existing objective. Evaluation uses native CE.')


def echo_adjust_definition(method):
    definition = ('Mix only. At each t, collect the distinct input tokens x[j+1] for j<t with x[j]=x[t]. '
                  'The candidate set uses only visible inputs. ')
    if method == 'echo_adjust_roll':
        definition += ('Roll the candidate sets by +1 along the batch axis at fixed offsets. '
                       'Use the receiving row\'s target to determine its weight. ')
    return (definition + 'Set w(v)=1-c for candidate tokens and 1 elsewhere, with c=mix_extra. '
            'Use one FP32 log-softmax of the original logits. Compute the corrected token NLL as '
            '-log p(y)-log w(y)+log(sum_v p(v)*w(v)). Average over kept positions with weights w(y), '
            'dividing by their sum. Record native CE, the count of kept targets with w(y)=1-c, and '
            'credit_raw=(corrected loss-native CE)/c. Review and evaluation use native CE.')


def first_e23_settings(method):
    record = dict(method=method, phase='mix', positions='Supervised tail targets absent from their document '
                  'prefix through the current input, as in first_tail.', denominator='All valid targets',
                  base_loss='Keep full-vocabulary CE on all valid targets.')
    if method == 'first_raw':
        return dict(record, extra_loss='Full-vocabulary CE on the selected positions.')
    score = {'first_ready': 'p', 'first_unready': '1 - p', 'first_rotate': 'p'}[method]
    return dict(record, extra_loss='Weighted CE within the full tail vocabulary.',
                probability='Detached FP32 probability mass of the full tail vocabulary from the existing logits.',
                weight_score=score, smoothing=FIRST_WEIGHT_SMOOTHING,
                normalization='Divide each smoothed score by its mean over the selected targets in the batch.',
                roll=1 if method == 'first_rotate' else 0,
                order='Batch-major then position-major among selected targets.')


def credit_groups(groups, device, cfg):
    """Keep vocabulary membership and ordered class indices resident for the run."""
    if not (cfg.keys() & (CREDIT_OPTIONS | TASK_OPTIONS | {'write_method', 'ffn_velocity'}) or
            cfg.get('row_scope') == 'tail' and cfg['row_scale'] != 1.):
        return None
    assert (groups >= 0).all()
    common = torch.as_tensor(groups <= 1, device=device)
    assert common.any() and (~common).any()
    return common, common.nonzero(as_tuple=True)[0], (~common).nonzero(as_tuple=True)[0]


def credit_spec(cfg, phase):
    if phase == 'mix' and 'mix_credit' in cfg:
        return cfg['mix_credit'], cfg['mix_extra']
    if phase == 'review' and 'review_credit' in cfg:
        return cfg['review_credit'], 1.
    return None, 0.


def within_ce(logits, rows, labels, classes, *, excluded=None, reduction='sum'):
    """Gather just the supervised class rectangle and remap its token IDs."""
    targets = torch.searchsorted(classes, labels)
    selected = logits[rows[:, None], classes].float()
    if excluded is not None:
        selected = selected.masked_fill(excluded, -torch.inf)
    return F.cross_entropy(selected, targets, reduction=reduction)


@torch.no_grad()
def first_credit_weights(logits, rows, tail_ids, method):
    scores = logits[rows].float()
    scores = scores - scores.amax(dim=-1, keepdim=True)
    tail_mass = (scores.index_select(-1, tail_ids).logsumexp(-1) - scores.logsumexp(-1)).exp()
    score = 1. - tail_mass if method == 'first_unready' else tail_mass
    weights = score + FIRST_WEIGHT_SMOOTHING
    weights = weights / weights.mean()
    return weights.roll(1) if method == 'first_rotate' else weights


def first_tail_credit(logits, x, y, rows, common, tail_ids, method):
    """Score supervised tail targets absent through the current input position."""
    batch, length = x.shape
    positions = torch.arange(length, device=x.device)
    first = x.new_full((batch, common.numel()), length)
    first.scatter_reduce_(1, x, positions.expand_as(x), reduce='amin')
    docs, offsets = rows // length, rows % length
    labels = y.flatten()[rows]
    selected = ~common[labels] & (first[docs, labels] > offsets)
    rows, labels = rows[selected], labels[selected]
    count = rows.numel()
    if not count:
        return logits.new_zeros((), dtype=torch.float32), count
    flat = logits.flatten(0, 1)
    if method == 'first_raw':
        return F.cross_entropy(flat[rows].float(), labels, reduction='sum'), count
    if count > 1 and method in FIRST_WEIGHTED_METHODS:
        weights = first_credit_weights(flat, rows, tail_ids, method)
        losses = within_ce(flat, rows, labels, tail_ids, reduction='none')
        return (losses * weights).sum(), count
    excluded = None
    if method == 'first_choice':
        excluded = first[docs[selected, None], tail_ids] <= offsets[selected, None]
    return within_ce(flat, rows, labels, tail_ids, excluded=excluded), count


def router_credit_loss(logits, x, y, keep, groups, lm, method, phase):
    if method == 'lm':
        return lm
    common, common_ids, tail_ids = groups
    rows = keep.flatten().nonzero(as_tuple=True)[0]
    if method == 'first' and phase == 'mix':
        numerator, count = first_tail_credit(logits, x, y, rows, common, tail_ids, 'first_tail')
        if not count:
            return logits[..., 0].float().masked_select(keep).sum() * 0.
        return numerator / rows.numel()

    scores = logits.flatten(0, 1)[rows].float()
    common_scores = scores.index_select(-1, common_ids)
    tail_scores = scores.index_select(-1, tail_ids)
    common_max = common_scores.amax(-1, keepdim=True)
    tail_max = tail_scores.amax(-1, keepdim=True)
    common_log_partition = (common_scores - common_max).logsumexp(-1)
    tail_log_partition = (tail_scores - tail_max).logsumexp(-1)
    common_log_odds = ((common_max - tail_max).squeeze(-1)
                       + (common_log_partition - tail_log_partition))
    gold_common = common[y.flatten()[rows]]
    mass = F.softplus(torch.where(gold_common, -common_log_odds, common_log_odds)).mean()
    return mass if method == 'mass' else lm - mass


def echo_mask(x, y):
    """Mark answers that match a strictly earlier transition in the visible input."""
    positions = torch.arange(x.shape[1], device=x.device)
    earlier = positions[:-1] < positions[:, None]
    same_input = x.unsqueeze(-1) == x[:, None, :-1]
    same_successor = y.unsqueeze(-1) == x[:, None, 1:]
    return (earlier & same_input & same_successor).any(dim=-1)


def query_auxiliary(score, mass, x, y, teacher):
    target = echo_mask(x, y).float()
    if teacher == 'shuffle':
        target = target.roll(1, dims=0)
    with torch.autocast(device_type=score.device.type, enabled=False):
        raw = (mass * F.binary_cross_entropy_with_logits(score, target, reduction='none')).mean()
    return raw, (target.sum(), mass.sum(), (mass * target).sum())


def echo_candidates(x, vocab):
    """Return a Boolean vocabulary-membership mask for each visible prefix."""
    batch, length = x.shape
    positions = torch.arange(length, device=x.device)
    earlier = positions[:-1] < positions[:, None]
    same = x.unsqueeze(-1) == x[:, None, :-1]
    doc, query, prior = (earlier & same).nonzero(as_tuple=True)
    # Scatter each position/token pair once, including when several predecessors share a successor.
    indices = ((doc * length + query) * vocab + x[doc, prior + 1]).unique()
    mask = torch.zeros(batch * length * vocab, device=x.device, dtype=torch.bool)
    return mask.scatter_(0, indices, True).view(batch, length, vocab)


def adjusted_echo_loss(logits, x, y, rows, method, coefficient):
    # Rolling the input rows first moves their entire causal candidate sets together.
    donor = x.roll(1, dims=0) if method == 'echo_adjust_roll' else x
    candidates = echo_candidates(donor, logits.shape[-1]).flatten(0, 1)[rows]
    targets = y.flatten()[rows, None]
    logp = logits.flatten(0, 1)[rows].float().log_softmax(dim=-1)
    gold = -logp.gather(-1, targets).squeeze(-1)
    hit = candidates.gather(-1, targets).squeeze(-1)
    match_weight = 1. - coefficient
    weights = torch.where(hit, match_weight, 1.).to(logp.dtype)
    probability = logp.exp()
    # Sum the two nonnegative pieces directly to avoid cancellation at high match mass.
    mass = torch.where(candidates, probability * match_weight, probability).sum(-1)
    correction = mass.log().masked_fill(~candidates.any(dim=-1), 0.)
    adjusted = gold - math.log1p(-coefficient) * hit + correction
    return gold.mean(), (weights * adjusted).sum() / weights.sum(), int(hit.sum())


def credit_loss(logits, y, keep, groups, method, coefficient, *, x=None):
    """Return native CE for accounting, LM loss for backward, and credit telemetry."""
    rows = keep.flatten().nonzero(as_tuple=True)[0]
    denominator = rows.numel()
    assert denominator > 0
    if method in e82_policy.METHODS:
        ce, lm, stats = e82_policy.loss(logits, y, rows, groups, method, coefficient)
        raw, count, *policy_values = torch.stack([value.detach() for value in stats]).tolist()
        fields = dict(zip(CREDIT_FIELDS, (raw, coefficient, raw * coefficient, denominator, int(count)), strict=True))
        fields.update(zip(e82_policy.FIELDS, policy_values, strict=True))
        return ce, lm, fields
    raw = logits.new_zeros((), dtype=torch.float32)
    count = 0
    if method in ECHO_ADJUST_METHODS:
        ce, lm, count = adjusted_echo_loss(logits, x, y, rows, method, coefficient)
        raw = float((lm - ce).detach()) / coefficient
        return ce, lm, dict(zip(CREDIT_FIELDS, (raw, coefficient, coefficient * raw, denominator, count), strict=True))
    if method in ECHO_CREDIT_METHODS:
        selected = echo_mask(x, y)
        if method == 'echo_roll':
            selected = selected.roll(1, dims=0)
        selected = selected & keep
        count = int(selected.sum())
        if count in (0, denominator):
            ce = lm = masked_ce(logits, y, keep)
        else:
            labels = y.masked_fill(~keep, -100)
            per_position = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                                           ignore_index=-100, reduction='none')
            ce = per_position.sum() / denominator
            selected_ce = per_position[selected.flatten()].sum() / denominator
            fraction = count / denominator
            raw = (ce * fraction - selected_ce) / (1. - coefficient * fraction)
            lm = ce + coefficient * raw
        raw = float(raw.detach())
        return ce, lm, dict(zip(CREDIT_FIELDS, (raw, coefficient, coefficient * raw, denominator, count), strict=True))
    common, common_ids, tail_ids = groups
    if method == 'within_common':
        labels = y.flatten()[rows]
        assert common[labels].all(), 'review supervision must be common'
        count = denominator
        lm = within_ce(logits.flatten(0, 1), rows, labels, common_ids) / denominator
        # Backpropagate the conditional loss directly so outside-class gradients are exactly zero.
        ce = masked_ce(logits.detach(), y, keep)
        raw = lm.detach() - ce
    elif method == 'raw_tail':
        labels = y.masked_fill(~keep, -100)
        per_position = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                                       ignore_index=-100, reduction='none')
        tail = ~common[y.flatten()[rows]]
        count = int(tail.sum())
        ce = per_position.sum() / denominator
        raw = per_position[rows].masked_fill(~tail, 0.).sum() / denominator
        lm = ce + coefficient * raw
    else:
        ce = masked_ce(logits, y, keep)
        if method == 'within_tail':
            labels = y.flatten()[rows]
            tail = ~common[labels]
            labels = labels[tail]
            count = labels.numel()
            if count:
                raw = within_ce(logits.flatten(0, 1), rows[tail], labels, tail_ids) / denominator
            lm = ce + coefficient * raw
        elif method in FIRST_CREDIT_METHODS:
            numerator, count = first_tail_credit(logits, x, y, rows, common, tail_ids, method)
            raw = numerator / denominator
            lm = ce + coefficient * raw if count else ce
        else:
            lm = ce
    raw = float(raw.detach())
    return ce, lm, dict(credit_raw=raw, credit_coefficient=coefficient, credit_weighted=coefficient * raw,
                        credit_denominator=denominator, credit_count=count)


def clock(optimizer, parameters, expected):
    for param in parameters:
        if expected:
            assert optimizer.state[param]['step'].item() == expected
        else:
            assert param not in optimizer.state


def check_clocks(model, optimizer, adapters, step, adapter_steps, bank_steps=None):
    clock(optimizer, model.base.parameters(), PARENT_STEPS + step)
    if adapters is None:
        return
    if bank_steps is None:
        split = getattr(model.adapters[e86_split.LAYER], 'split', None) if len(model.adapters) > e86_split.LAYER else None
        focus = getattr(model.adapters[e93_fallback.LAYER], 'focus', None) if len(model.adapters) > e93_fallback.LAYER else None
        fallback = focus.fallback if focus is not None else None
        mix_only = {}
        if split is not None:
            mix_only.update(dict.fromkeys(split.predictor.parameters(), min(step, split.mix_steps)))
        if fallback is not None:
            mix_only.update(dict.fromkeys(fallback.parameters(), min(step, fallback.mix_steps)))
        for group, expected in zip(adapters.param_groups, adapter_steps, strict=True):
            for param in group['params']:
                clock(adapters, (param,), mix_only[param] if param in mix_only else expected)
    else:
        for adapter, gate, bank in zip(model.adapters, adapter_steps, bank_steps, strict=True):
            clock(adapters, adapter.gate.parameters(), gate)
            clock(adapters, (adapter.private,), bank)


def path_writes(path_grad, eligible, eligible_private, probe_write):
    return (probe_write or (path_grad == 'ste' and eligible > 0),
            probe_write or eligible_private > 0)


def path_adapters(model, path_grad, counts, probe_layer, admitted, adapter_steps, bank_steps):
    """Clear skips per tensor before the shared adapter clip and AdamW step."""
    active, fields = [], {}
    for layer, (adapter, (eligible, eligible_private)) in enumerate(zip(model.adapters, counts, strict=True)):
        gate_write, bank_write = path_writes(path_grad, eligible, eligible_private, admitted > 0 and layer == probe_layer)
        for params, write in ((adapter.gate.parameters(), gate_write), ((adapter.private,), bank_write)):
            for param in params:
                if write:
                    assert param.grad is not None
                    active.append(param)
                else:
                    param.grad = None
        adapter_steps[layer] += int(gate_write)
        bank_steps[layer] += int(bank_write)
        fields.update({f'factual_l{layer}_eligible': eligible, f'factual_l{layer}_eligible_private': eligible_private,
                       f'bank_l{layer}_steps': bank_steps[layer]})
    return active, fields


@torch.no_grad()
def clip_write_adapters(active, native_private_norms):
    """Preserve the native gate scale when the substituted private norm changes."""
    gradients = [param.grad for param in active]
    norms = torch._foreach_norm(gradients, 2.)
    replacement_norm = torch.linalg.vector_norm(torch.stack(norms))
    native_norm = torch.linalg.vector_norm(torch.stack([
        native_private_norms[param] if param in native_private_norms else norm
        for param, norm in zip(active, norms, strict=True)
    ]))
    assert torch.isfinite(replacement_norm) and torch.isfinite(native_norm)
    private_scale = (1. / (replacement_norm + 1e-6)).clamp(max=1.)
    gate_scale = (1. / (native_norm + 1e-6)).clamp(max=1.)
    private = [param.grad for param in active if param in native_private_norms]
    gates = [param.grad for param in active if param not in native_private_norms]
    if private:
        torch._foreach_mul_(private, private_scale)
    if gates:
        torch._foreach_mul_(gates, gate_scale)
    return float(replacement_norm)


def routing_columns(out):
    fields = {f'ffn_l{i}_expert{j}_load': value for i, layer in enumerate(out['loads'].detach().tolist())
              for j, value in enumerate(layer)}
    probabilities = out['route_probs']
    if probabilities is not None:
        mass = probabilities.mean(dim=(1, 2)).tolist()
        top = F.one_hot(out['route_choices'], ROUTES).float().mean(dim=(1, 2)).tolist()
        fields.update({f'k_l{i}_route{j}_{kind}': value for kind, layers in (('mass', mass), ('top1', top))
                       for i, layer in enumerate(layers) for j, value in enumerate(layer)})
    if 'mass_groups' in out:
        counts = F.one_hot(out['mass_groups'], ROUTES).sum(dim=(1, 2)).tolist()
        for layer, values in enumerate(counts):
            fields.update(zip(mass_group_columns(layer), values, strict=True))
    return fields


@torch.no_grad()
def step_scaled_rows(optimizer, weight, rows, scale):
    """Apply AdamW once, then multiply its actual displacement on selected rows."""
    before = weight[rows].clone()
    optimizer.step()
    weight[rows] = before + (weight[rows] - before) * scale


def head_write_active(spec, phase):
    return spec['scale'] != 1. and spec['phase'] in ('both', phase)


def head_write_settings(cfg, *, dim, heads):
    spec = cfg['head_write']
    width = dim // heads
    start = spec['head'] * width
    triggered = sum(cfg[phase] for phase in ('mix', 'review') if head_write_active(spec, phase))
    return dict(spec, output_rows=[start, start + width], parameters=len(spec['part']) * width * dim,
                triggered_steps=triggered,
                definition='After one native AdamW step, replace the selected output rows by old + scale * '
                           '(new - old), including weight decay. Preserve gradients, moments and clocks. '
                           'Scale one and phases outside scope take the native step directly.')


@torch.no_grad()
def step_head_write(optimizer, base, spec, phase):
    if not head_write_active(spec, phase):
        optimizer.step()
        return dict(head_write_active=0, head_write_parameters=0)
    attn = base.layers[spec['layer']].attn
    start = spec['head'] * base.head_dim
    rows = slice(start, start + base.head_dim)
    views = [getattr(attn, f'{part}_proj').weight[rows] for part in spec['part']]
    before = [view.clone() for view in views]
    optimizer.step()
    scale = spec['scale']
    for view, old in zip(views, before, strict=True):
        view.copy_(old if scale == 0. else old + (view - old) * scale)
    return dict(head_write_active=1, head_write_parameters=sum(view.numel() for view in views))


def update(model, optimizer, adapters, x, y, keep, step, cfg, adapter_steps, bank_steps=None, *, groups=None):
    """Train the full base and advance only adapter groups with a write."""
    optimizer.zero_grad(set_to_none=True)
    if adapters is not None:
        adapters.zero_grad(set_to_none=True)
    layer = offset = None
    positions = None
    if model.mode == 'split' and 'path_only' not in cfg:
        layer, offset, positions = probe_selection(step, model.base.depth, x.shape[1], cfg['stride'], x.device)
    probe = stats = None
    advantage = 'advantage_scale' in cfg
    path_grad = cfg.get('path_grad')
    path_options = dict(path_grad=path_grad, cut=cfg['cut']) if path_grad is not None else {}
    mass_fields = {}
    if 'mass_rule' in cfg:
        path_options['mass_bootstrap'] = step == 1
        mass_fields['mass_bootstrap'] = int(path_options['mass_bootstrap'])
    teaching = 'transfer_method' in cfg
    task_enabled = 'task_method' in cfg
    task_mix = task_enabled and step <= cfg['mix']
    if teaching:
        capture = e7_transfer.capture(model, step)
    elif task_mix:
        capture = e9_task.capture(model)
    else:
        capture = nullcontext()
    ffn_write = nullcontext()
    if 'ffn_write' in cfg and model.training and torch.is_grad_enabled():
        ffn_write = e51_write.capture(model, cfg['ffn_write'], cfg['seed'], step)
    velocity_enabled = 'ffn_velocity' in cfg
    velocity_mix = velocity_enabled and step <= cfg['mix']
    velocity_capture = (e66_velocity.capture(model, optimizer, x, groups[0], step, cfg['ffn_velocity'])
                        if velocity_mix else nullcontext())
    teacher = query_teacher(cfg)
    query_mix = teacher in ('echo', 'shuffle') and step <= cfg['mix']
    query_capture = model.adapters[cfg['focus']['layer']].focus.capture_query() if query_mix else nullcontext()
    writer_enabled = 'focus' in cfg and 'writer' in cfg['focus']
    writer_mix = writer_enabled and step <= cfg['mix'] and model.training and torch.is_grad_enabled()
    policy_enabled = cfg.get('mix_credit') in e82_policy.METHODS
    policy_mix = policy_enabled and step <= cfg['mix']
    split = model.adapters[e86_split.LAYER].split if 'ffn_split' in cfg else None
    split_mix = split is not None and policy_mix
    split_capture = nullcontext()
    if split_mix:
        target = (~groups[0][y]).float()
        split_capture = split.capture(target)
    writer_capture = nullcontext()
    if writer_mix:
        spec = cfg['focus']
        writer_focus = model.adapters[spec['layer']].focus
        writer_capture = writer_focus.capture_writer()
    credit_path = cfg.get('credit_path')
    routed_credit = policy_mix and credit_path is not None
    head_capture = e89_credit.capture(model.base) if routed_credit else nullcontext()
    fallback = model.adapters[e93_fallback.LAYER].focus.fallback if 'q_fallback' in cfg else None
    fallback_capture = fallback.capture(policy_mix) if fallback is not None else nullcontext()
    fallback_raw = None
    basis_enabled = 'query_basis' in cfg
    basis_sample = basis_enabled and e95_signed.sampled(cfg, step)
    basis = (e95_signed.capture(model.adapters[cfg['focus']['layer']].focus) if basis_sample else nullcontext())
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        with (capture as captured, ffn_write, velocity_capture as cap, query_capture as query_sites,
              writer_capture as writer_sites, split_capture as split_sites, head_capture as head_inputs,
              fallback_capture as fallback_sites, basis as basis_sites):
            out = model(x, probe_layer=layer, positions=positions, trace_choices=True, **path_options)
            if basis_sample:
                (basis_observed,) = basis_sites
            if fallback is not None:
                (fallback_sample,) = fallback_sites
            if split_mix:
                prediction, switches = split_sites
            if query_mix:
                score, mass = query_sites.pop()
            if writer_mix:
                writer_sample = writer_sites.pop()
        credit_fields = {}
        if policy_mix:
            rows = keep.flatten().nonzero(as_tuple=True)[0]
            assert rows.numel() > 0
            coefficient = cfg['mix_extra']
            adjoint = None
            if routed_credit:
                (hidden,) = head_inputs
                assert hidden.shape == (*x.shape, model.base.dim)
                adjoint = (hidden, model.base.lm_head.weight, credit_path)
            ce, lm, policy_stats = e82_policy.loss(out['logits'], y, rows, groups, cfg['mix_credit'],
                                                 coefficient, adjoint=adjoint)
        elif cfg.keys() & CREDIT_OPTIONS:
            phase = 'mix' if step <= cfg['mix'] else 'review'
            method, coefficient = credit_spec(cfg, phase)
            ce, lm, credit_fields = credit_loss(out['logits'], y, keep, groups, method, coefficient, x=x)
        else:
            ce = lm = masked_ce(out['logits'], y, keep)
        total = lm + BALANCE * out['aux']
        if fallback is not None:
            # Substitute an in-vocabulary index before lookup at ignored positions.
            fallback_tail = keep & ~groups[0][y.masked_fill(~keep, 0)]
            if policy_mix and fallback.method in e93_fallback.TEACHERS:
                fallback_raw = e93_fallback.auxiliary(fallback_sample[0], fallback_tail, keep, fallback.method)
                total = total + e93_fallback.BCE_COEFFICIENT * fallback_raw
        if split_mix:
            split_raw, split_stats = e86_split.auxiliary(prediction, switches, target)
            total = total + e86_split.BCE_COEFFICIENT * split_raw
        if query_mix:
            query_raw, query_stats = query_auxiliary(score, mass, x, y, teacher)
            total = total + QUERY_COEFFICIENT * query_raw
        if positions is not None:
            options = dict(advantage_scale=cfg['advantage_scale'], public=cfg['public']) if advantage else {}
            probe, stats = split_loss(out, y.index_select(1, positions), keep.index_select(1, positions),
                                      cut=cfg['cut'], **options)
    admitted = int(stats['admitted']) if stats is not None else 0
    supervised = int(stats['supervised']) if stats is not None else 0
    if admitted:
        total = total + probe
    write_enabled = 'write_method' in cfg
    write_mix = write_enabled and step <= cfg['mix']
    write_fields = {}
    if write_mix:
        assert keep.all(), 'private write replacement requires full mix supervision'
        replacement, write_fields = e10_write.write_gradients(
            model, out['logits'], x, y, groups, cfg['write_method'], step)
    elif write_enabled:
        write_fields = e10_write.zero_fields()
    if 'router_credit' in cfg:
        router_params = tuple(model.adapters.parameters())
        router_loss = router_credit_loss(out['logits'], x, y, keep, groups, lm, cfg['router_credit'], phase)
        router_grads = torch.autograd.grad(router_loss, router_params, retain_graph=True)
    total.backward()
    if writer_mix:
        writer_stats = e81_write.apply(writer_focus.projection.weight, writer_sample, spec['writer'])
        del writer_sample
    velocity_fields = {}
    if velocity_mix:
        assert cap.enabled
        velocity_fields = dict(e66_enabled=1, **e66_velocity.apply(cap))
        if step == cfg['mix']:
            del model._e66_previous_write
    elif velocity_enabled:
        velocity_fields = dict.fromkeys((*VELOCITY_COUNTS, *VELOCITY_VALUES))
        velocity_fields['e66_enabled'] = 0
    if 'router_credit' in cfg:
        for param, grad in zip(router_params, router_grads, strict=True):
            param.grad = grad
    if write_mix:
        private = tuple(adapter.private for adapter in model.adapters)
        native_private_norms = dict(zip(private, torch._foreach_norm([param.grad for param in private], 2.), strict=True))
        write_fields.update(e10_write.replace_gradients(model, replacement))
    transfer_fields = {}
    if teaching:
        transfer_fields = e7_transfer.teach(captured, adapters, cfg['transfer_method'],
                                            cfg['transfer_coefficient'], cfg['cut'])
        transfer_fields['transfer_supervised_fraction'] = transfer_fields['transfer_supervised'] / x.numel()
    task_fields = {}
    if task_enabled:
        coefficient = cfg['task_coefficient']
        if task_mix:
            labels = e9_task.task_labels(x, y, groups[0])
            task_fields = e9_task.teach(captured, labels, cfg['task_method'], coefficient)
        else:
            task_fields = e9_task.zero_fields(coefficient)
    base_parameters = list(model.base.parameters())
    assert all(param.grad is not None for param in base_parameters)
    base_norm = torch.nn.utils.clip_grad_norm_(base_parameters, 1., foreach=True, error_if_nonfinite=True)
    adapter_norm = None
    path_fields = {}
    if adapters is not None:
        if path_grad is not None:
            active, path_fields = path_adapters(model, path_grad, out['factual_counts'].tolist(),
                                                layer, admitted, adapter_steps, bank_steps)
        else:
            live = [group['layer'] for group in adapters.param_groups if model.mode == 'continuous' or
                    (admitted and group['layer'] == layer)]
            active = []
            predictors = set(split.predictor.parameters()) if split is not None else set()
            frozen = set()
            if fallback is not None:
                fallback_params = set(fallback.parameters())
                assert all((param.grad is not None) == policy_mix for param in fallback_params)
                if not policy_mix:
                    frozen = fallback_params
            if split is not None:
                assert all((param.grad is not None) == split_mix for param in predictors)
                if split_mix:
                    torch.nn.utils.clip_grad_norm_(tuple(split.predictor.parameters()), 1., foreach=True,
                                                   error_if_nonfinite=True)
            for group in adapters.param_groups:
                writing = group['layer'] in live
                parameters = [param for param in group['params'] if param not in predictors and param not in frozen]
                assert all((param.grad is not None) == writing for param in parameters)
                if writing:
                    active.extend(parameters)
                    adapter_steps[group['layer']] += 1
        if active:
            if write_mix:
                adapter_norm = clip_write_adapters(active, native_private_norms)
            else:
                adapter_norm = float(torch.nn.utils.clip_grad_norm_(active, 1., foreach=True, error_if_nonfinite=True))
            adapters.step()
    detail_fields = {}
    detail_mix = 'detail_write' in cfg and policy_mix
    if detail_mix:
        detail_before = e94_detail.capture(model.base)
    head_fields = {}
    if 'head_write' in cfg:
        phase = 'mix' if step <= cfg['mix'] else 'review'
        head_fields = step_head_write(optimizer, model.base, cfg['head_write'], phase)
    elif 'row_scale' in cfg and cfg['row_scale'] != 1. and step <= cfg['mix']:
        weight = getattr(model.base, ROW_TABLES[cfg['row_source']]).weight
        weight_rows = groups[2] if cfg['row_scope'] == 'tail' else slice(None)
        step_scaled_rows(optimizer, weight, weight_rows, cfg['row_scale'])
    else:
        optimizer.step()
    if detail_mix:
        detail_fields = e94_detail.apply(model.base, detail_before, model.detail_axes, cfg['detail_write'])
    elif 'detail_write' in cfg:
        detail_fields = dict.fromkeys(e94_detail.FIELDS, 0)
    query_fields = {}
    writer_fields = {}
    split_fields = dict.fromkeys(e86_split.FIELDS, 0) if split is not None else {}
    if policy_mix:
        values = (ce, out['aux'], total, base_norm, *policy_stats)
        if split_mix:
            values += (split_raw, *split_stats)
        loss, aux, objective, base_grad, raw, count, *diagnostics = torch.stack(
            [value.detach() for value in values]).tolist()
        policy_values = diagnostics[:len(e82_policy.FIELDS)]
        if split_mix:
            raw_bce, *split_values = diagnostics[len(e82_policy.FIELDS):]
            split_fields = e86_split.fields(raw_bce, split_values)
        credit_fields = dict(zip(CREDIT_FIELDS, (raw, coefficient, raw * coefficient, rows.numel(), int(count)),
                                 strict=True))
        credit_fields.update(zip(e82_policy.FIELDS, policy_values, strict=True))
        if teacher is not None:
            query_fields = dict.fromkeys(QUERY_FIELDS, 0)
    elif writer_mix:
        values = (ce, out['aux'], total, base_norm, *writer_stats)
        loss, aux, objective, base_grad, *stats_host = torch.stack([value.detach() for value in values]).tolist()
        query_fields = dict.fromkeys(QUERY_FIELDS, 0)
        writer_fields = dict(zip(e81_write.FIELDS, (1, *stats_host), strict=True))
    elif query_mix:
        values = (ce, out['aux'], total, base_norm, query_raw, *query_stats)
        loss, aux, objective, base_grad, raw, count, mass_sum, weighted_target = torch.stack(
            [value.detach() for value in values]).tolist()
        query_fields = dict(query_raw=raw, query_coefficient=QUERY_COEFFICIENT,
                            query_weighted=QUERY_COEFFICIENT * raw, query_target_count=int(count),
                            query_mass=mass_sum, query_weighted_target=weighted_target)
    else:
        loss, aux, objective = (float(value.detach()) for value in (ce, out['aux'], total))
        base_grad = float(base_norm)
        if teacher is not None:
            query_fields = dict.fromkeys(QUERY_FIELDS, 0)
        if writer_enabled:
            writer_fields = dict.fromkeys(e81_write.FIELDS, 0)
        if policy_enabled:
            credit_fields.update(dict.fromkeys(e82_policy.FIELDS, 0.))
    if fallback is not None:
        credit_fields.update(e93_fallback.fields(fallback_sample, fallback_tail, keep, policy_mix, fallback_raw))
    if credit_path is not None:
        credit_fields[e89_credit.WIDTH_FIELD] = groups[2].numel() if credit_fields['credit_count'] else 0
    basis_fields = {}
    if basis_sample:
        basis_fields = e95_signed.diagnostics(basis_observed, x, y, keep, groups[0], echo_mask(x, y))
    elif basis_enabled:
        basis_fields = dict.fromkeys(e95_signed.FIELDS, 0)
    if teaching:
        objective += transfer_fields['transfer_weighted']
    if task_enabled:
        objective += task_fields['task_weighted']
    assert all(math.isfinite(value) for value in (loss, aux, objective))
    sites = x.shape[0] * positions.numel() if positions is not None else 0
    probe_fields = {}
    probe_raw = float(probe.detach()) if probe is not None else None
    if advantage:
        names = ('probe_nll', 'advantage_raw', *ADVANTAGE_METRICS)
        values = dict(zip(names, torch.stack([stats[key] for key in names]).tolist(), strict=True))
        assert all(math.isfinite(value) for value in values.values())
        probe_raw = values['probe_nll']
        probe_fields = dict(probe_advantage_raw=values['advantage_raw'],
                            **{f'probe_{key}': values[key] if supervised else None for key in ADVANTAGE_METRICS})
    return dict(ce=loss, aux=aux, objective=objective, base_grad_norm=base_grad,
                adapter_grad_norm=adapter_norm, probe_layer=layer, probe_offset=offset, probe_sites=sites,
                probe_raw=probe_raw, **probe_fields,
                probe_supervised=supervised, probe_admitted=admitted,
                probe_admitted_fraction=admitted / supervised if supervised else None,
                probe_mean_posterior_public=float(stats['mean_posterior_public']) if supervised else None,
                probe_disagreement=float(stats['disagreement']) if supervised else None,
                probe_mixture_nll=float(stats['mixture_nll']) if supervised else None,
                trial_positions=ROUTES * sites,
                upper_trial_positions=ROUTES * sites * (model.base.depth - layer - 1) if sites else 0,
                **credit_fields, **transfer_fields, **task_fields, **write_fields, **path_fields, **mass_fields,
                **velocity_fields, **head_fields, **query_fields, **writer_fields, **split_fields,
                **detail_fields, **basis_fields, **routing_columns(out))


def log_update(events, row, lr):
    guide = None if row['probe_raw'] is None else {'probe': (row['probe_raw'], 1.)}
    if 'probe_advantage_raw' in row:
        guide['advantage'] = (row['probe_advantage_raw'], 1.)
    if 'credit_raw' in row:
        guide = dict(guide or {}, credit=(row['credit_raw'], row['credit_coefficient']))
    if 'transfer_raw' in row:
        guide = dict(guide or {}, transfer=(row['transfer_raw'], row['transfer_coefficient']))
    if 'task_raw' in row:
        guide = dict(guide or {}, task=(row['task_raw'], row['task_coefficient']))
    if 'query_raw' in row:
        guide = dict(guide or {}, query=(row['query_raw'], row['query_coefficient']))
    if 'es_bce_raw' in row:
        guide = dict(guide or {}, es_bce=(row['es_bce_raw'], row['es_bce_coefficient']))
    if 'qf_bce_raw' in row:
        guide = dict(guide or {}, qf_bce=(row['qf_bce_raw'], row['qf_bce_coefficient']))
    extra = {key: value for key, value in row.items() if key not in ('step', 'phase') and value is not None}
    events.log(row['step'], row['answers_total'], row['answers'], row['ce'], lr,
               extra=extra, balance=row['aux'], guide=guide)
    if 'write_loss' in row:
        for axis, tick in (('updates', row['step']), ('tokens', row['answers_total'])):
            for key in e10_write.WRITE_FIELDS:
                events.tb.add_scalar(f'{axis}/write_diagnostics/{key}', row[key], tick)


@contextmanager
def event_writer(out):
    from events import ObjectiveEvents
    from torch.utils.tensorboard import SummaryWriter

    class RunEvents(ObjectiveEvents):
        def __init__(self, writer):
            self.tb, self.prev = writer, 0

    with SummaryWriter(log_dir=str(out / 'tensorboard')) as writer:
        yield RunEvents(writer)


@contextmanager
def evaluating(model):
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(training)


def predict(model, x):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        return model(x)['logits']


def evaluate(model, held, batch, masks, *, initial=False):
    losses = []
    with evaluating(model):
        score_start = initial and model.reuse_gate in SCORE_GATES
        if score_start:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            native = E1(model.base, 'standard', ffn_execution='selected').eval()
        for words in held.split(batch):
            x, y = words[:, :-1], words[:, 1:]
            logits = predict(model, x)
            if score_start:
                with sdpa_kernel(SDPBackend.MATH):
                    expected = predict(native, x)
                torch.testing.assert_close(logits, expected, atol=0., rtol=0.)
            elif initial:
                # Check the full evaluation support against the archived base.
                torch.testing.assert_close(logits, predict(model.base, x), atol=0., rtol=0.)
            if not losses:
                first = logits.detach().cpu()
            losses.append(per_position_ce(logits.float(), y).cpu().numpy())
    values = np.concatenate(losses)
    rows = list(data.bucket_stats(values, masks))
    return rows, report.document_sums(values, masks), first


def verify_tree(actual, expected):
    from torch.utils._pytree import tree_flatten

    a, a_spec = tree_flatten(actual)
    b, b_spec = tree_flatten(expected)
    assert a_spec == b_spec
    for left, right in zip(a, b, strict=True):
        if torch.is_tensor(left):
            torch.testing.assert_close(left, right, atol=0., rtol=0.)
        else:
            assert left == right


def checkpoint(path, model, optimizer, adapters, progress, cfg, refs, x, first, engine, telemetry):
    check_clocks(model, optimizer, adapters, progress['step'], progress['adapter_steps'], progress.get('bank_steps'))
    if 'exclude_query' in cfg:
        for adapter, record in zip(model.adapters, model.query_exclusion['layers'], strict=True):
            assert query_basis_sha256(adapter.query_excluded_basis) == record['sha256'], record['layer']
    payload = engine.snapshot(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                   adapter_optimizer=None if adapters is None else adapters.state_dict(),
                                   rng=telemetry.store_rng('cuda'), config=cfg, references=refs,
                                   step=progress['step'], data_cursor=progress['step'], tokens=progress['answers'],
                                   progress=progress))
    telemetry.save_state(path, payload)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    verify_tree(saved, payload)
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    if cfg.keys() & PROJECTION_SCALES:
        for group in optimizer.param_groups:
            group['lr'] = group['lr'].to(device=group['params'][0].device)
        verify_tree(engine.snapshot(optimizer.state_dict()), saved['optimizer'])
    if adapters is not None:
        adapters.load_state_dict(saved['adapter_optimizer'])
    telemetry.load_rng(saved['rng'])
    check_clocks(model, optimizer, adapters, progress['step'], progress['adapter_steps'], progress.get('bank_steps'))
    with evaluating(model):
        torch.testing.assert_close(predict(model, x).cpu(), first, atol=0., rtol=0.)


def bind(u, ledger, relative, names):
    root = u.ROOT / relative
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    files = {name: manifest['files'][name] for name in names}
    u.check_files(root, files)
    assert u.sha(path) == digest
    ledger[relative] = dict(manifest_sha256=digest, files=files)
    return root, manifest, digest


def load_base(u, engine, cfg, ledger, original_sha):
    asset, files = parent_asset(cfg), parent_files(cfg)
    root, manifest, digest = bind(u, ledger, asset, files)
    config, metrics = read_parent(u, root, manifest, cfg, original_sha)
    saved = torch.load(root / files[2], map_location='cpu', weights_only=False)
    assert saved['config'] == config and saved['step'] == saved['data_cursor'] == PARENT_STEPS
    assert saved['tokens'] == PARENT_TOKENS
    base, optimizer = engine.make_model(config)
    if cfg['lm'] in E70_SEEDS:
        e70_train.audit_payload(saved, base, config, PARENT_STEPS, PARENT_TOKENS)
    else:
        base.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    optimizer_parameters = [param for group in optimizer.param_groups for param in group['params']]
    assert len(optimizer_parameters) == len(set(optimizer_parameters))
    assert set(optimizer_parameters) == set(base.parameters())
    assert all(param.requires_grad and param.dtype == torch.float32 for param in base.parameters())
    clock(optimizer, base.parameters(), PARENT_STEPS)
    with torch.no_grad():
        for group in optimizer.param_groups:
            if cfg['lm'] in E70_SEEDS:
                group['lr'] = group['lr'].to(group['params'][0].device)
            group['lr'].copy_(group['lr'].new_tensor(cfg['lr']))
    fingerprint = engine.fingerprint(base)
    assert fingerprint == metrics['final']
    assert u.sha(root / 'manifest.json') == digest
    return base, optimizer, fingerprint


def projection_targets(cfg):
    """Return the nominal continuation rates for an opted-in arm."""
    if not cfg.keys() & PROJECTION_SCALES:
        return {}
    return {f'{kind}_lr': cfg['lr'] * cfg.get(f'{kind}_scale', 1.) for kind in ('qk', 'v')}


@torch.no_grad()
def set_projection_rates(base, optimizer, cfg):
    """Partition loaded native AdamW groups while keeping state keyed by parameter.

    For a fresh optimizer restoring a grouped continuation checkpoint, call
    this after loading the native optimizer and before loading the continuation
    optimizer state. Group and parameter order are deterministic.
    """
    targets = projection_targets(cfg)
    if not targets:
        return {}
    projection = {}
    for layer in base.layers:
        attn = layer.attn
        projection[id(attn.q_proj.weight)] = 'qk_lr'
        projection[id(attn.k_proj.weight)] = 'qk_lr'
        projection[id(attn.v_proj.weight)] = 'v_lr'

    groups, actual = [], {}
    for source in optimizer.param_groups:
        partitions = {name: [] for name in ('other', *targets)}
        for param in source['params']:
            partitions[projection.get(id(param), 'other')].append(param)
        for name, params in partitions.items():
            if not params:
                continue
            lr = source['lr'].to(device=params[0].device, copy=True)
            if name != 'other':
                lr.fill_(targets[name])
                value = lr.item()
                assert math.isfinite(value) and value > 0.
                assert name not in actual or actual[name] == value
                actual[name] = value
            groups.append(dict(source, params=params, lr=lr))
    assert actual.keys() == targets.keys()
    optimizer.param_groups[:] = groups
    return actual


def parameter_budget(model):
    base = model.base
    total = sum(p.numel() for p in model.parameters())
    base_total = sum(p.numel() for p in base.parameters())
    inactive_ffn = sum((base.experts - base.topk) * (layer.expert_w1[0].numel() + layer.expert_w2[0].numel())
                       for layer in base.layers)
    if model.mode == 'split':
        public = sum(param.numel() for adapter in model.adapters for param in adapter.gate.parameters())
        selected = public + sum(adapter.private[0].numel() for adapter in model.adapters)
    elif model.reuse_gate in ACTIVE_GATES:
        public = selected = sum(base.experts * (gate.in_features + 1) for gate in model.adapters)
    else:
        public = selected = total - base_total
    return dict(total=total, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                base_total=base_total, adapter_total=total - base_total,
                nominal_selected_private=base_total - inactive_ffn + selected,
                nominal_selected_public=base_total - inactive_ffn + public)


def layer_fingerprints(base, engine):
    prefixes = ['tok_emb.', 'final_norm.', 'lm_head.']
    for layer in range(base.depth):
        prefixes.extend(f'layers.{layer}.{group}' for group in ('attn.', 'norm1.', 'norm2.', 'router.', 'expert_w1', 'expert_w2'))
    return {prefix: engine.fingerprint(base, prefix) for prefix in prefixes}


def snapshot_sources(out, u, *, query=False, component=False, writer=False, policy=False, ffn_split=False):
    src = out / 'src'
    src.mkdir()
    modules = ('e1_model', 'nat_data', 'nat_report', 'nat_train', 'sae_collect', 'sae_step', 'nat_gain',
               'pair_response', 'per_layer', 'pyramid', 'universal', 'engine', 'util', 'terms', 'events', 'telemetry')
    script = Path(__file__).resolve()
    paths = (script, Path(e70_train.__file__).resolve(), script.with_name('test_e75_head.py'),
             Path(e76_focus.__file__).resolve(), script.with_name('test_e76_focus.py'),
             script.with_name('test_e1_train.py'), script.with_name('test_e5_objective.py'),
             script.with_name('test_e4_path.py'), script.with_name('test_e6_rank.py'),
             script.with_name('test_e8_query.py'), u.REPO / 'tools/check_assets.py',
             *(Path(importlib.import_module(name).__file__).resolve() for name in modules))
    paths += (Path(e7_transfer.__file__).resolve(), script.with_name('test_e7_training.py'),
              Path(e9_task.__file__).resolve(), script.with_name('test_e9_task.py'),
              script.with_name('test_e9_training.py'), Path(e10_write.__file__).resolve(),
              script.with_name('test_e10_write.py'), script.with_name('test_e10_training.py'),
              script.with_name('test_e11_pair.py'), script.with_name('test_e12_content.py'),
              script.with_name('test_e13_subspace.py'), script.with_name('test_e2e_corpus.py'),
              script.with_name('test_e15_credit.py'), Path(e16_nested.__file__).resolve(),
              script.with_name('test_e16_nested.py'), script.with_name('test_e16_route.py'),
              script.with_name('test_e18_control.py'), script.with_name('test_e20_reuse.py'),
              script.with_name('test_e22_router.py'), script.with_name('test_e23_credit.py'),
              script.with_name('test_e29_pair.py'), script.with_name('test_e30_history.py'),
              script.with_name('test_e30_bias.py'), script.with_name('test_e31_weight.py'),
              script.with_name('test_e32_relative.py'), script.with_name('e32_sparse.py'),
              script.with_name('test_e32_sparse.py'), script.with_name('test_e32_execution.py'),
              script.with_name('test_e33_gate.py'), script.with_name('test_e34_supply.py'),
              script.with_name('test_e35_choice.py'), script.with_name('test_e36_history.py'),
              script.with_name('test_e37_credit.py'), script.with_name('test_e38_context.py'),
              script.with_name('e39_parts.py'), script.with_name('test_e39_parts.py'),
              script.with_name('e50_feature.py'), script.with_name('test_e50_feature.py'),
              script.with_name('e51_write.py'), script.with_name('test_e51_write.py'),
              script.with_name('e52_complement.py'), script.with_name('test_e52_complement.py'),
              script.with_name('e53_match.py'), script.with_name('test_e53_match.py'),
              Path(e66_velocity.__file__).resolve(), script.with_name('test_e66_velocity.py'),
              script.with_name('test_e66_train.py'), script.with_name('e54_precision.py'), script.with_name('test_e54_precision.py'),
              script.with_name('test_e55_write.py'), script.with_name('test_e56_route.py'),
              script.with_name('test_e57_separate.py'), script.with_name('test_e1_model.py'),
              script.with_name('e60_keys.py'), script.with_name('test_e60_keys.py'), script.with_name('test_e61_credit.py'),
              script.with_name('test_e63_adjust.py'),
              script.with_name('e64_score.py'), script.with_name('test_e64_score.py'),
              script.with_name('e65_evidence.py'), script.with_name('test_e65_evidence.py'),
              script.with_name('e67_demand.py'), script.with_name('test_e67_demand.py'),
              script.with_name('e40_recall.py'), script.with_name('test_e40_recall.py'),
              script.with_name('test_e44_eval.py'), script.with_name('test_e48_eval.py'), script.with_name('test_e41_mass.py'), script.with_name('test_e42_context.py'))
    paths += (Path(e93_fallback.__file__).resolve(), script.with_name('test_e93_fallback.py'),
              Path(e94_detail.__file__).resolve(), script.with_name('test_e94_detail.py'),
              Path(e95_signed.__file__).resolve(), script.with_name('test_e95_signed.py'))
    paths += (Path(e81_write.__file__).resolve(), Path(e82_policy.__file__).resolve(),
              Path(e86_split.__file__).resolve(), Path(e89_credit.__file__).resolve(),
              script.with_name('test_e89_credit.py'))
    if ffn_split:
        paths += (script.with_name('test_e86_split.py'),)
    if query or writer or policy:
        paths += (script.with_name('test_e77_query.py'),)
    if policy:
        paths += (script.with_name('test_e82_policy.py'), script.with_name('e1_report.py'))
    if component:
        paths += (script.with_name('test_e79_component.py'),)
    if writer:
        paths += (script.with_name('test_e81_write.py'),)
    hashes = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    return hashes


def run(tag, cfg_path):
    import engine
    import telemetry
    import universal as u

    cfg = u.read(cfg_path)
    validate_config(cfg)
    assert tag.isidentifier()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    u.save(out / 'config.json', cfg)
    receipt = out / 'access.json'
    corpus = corpus_path(cfg)
    flags = [arg for path in (parent_asset(cfg), sae.ORIGINAL_CORPUS, corpus)
             for arg in ('--asset', u.registry_id(path))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    sources = snapshot_sources(out, u, query=query_teacher(cfg) is not None,
                               component='focus' in cfg and 'part' in cfg['focus'],
                               writer='focus' in cfg and 'writer' in cfg['focus'],
                               policy=cfg.get('mix_credit') in e82_policy.METHODS,
                               ffn_split='ffn_split' in cfg)
    ledger = {}
    _, _, original_sha = bind(u, ledger, sae.ORIGINAL_CORPUS, ())
    root, manifest, digest = bind(u, ledger, corpus, CORPUS_FILES)
    verify_corpus_manifest(cfg, manifest, digest)
    train, index, groups = (np.load(root / name, mmap_mode='r', allow_pickle=False) for name in CORPUS_FILES)
    reserved_end = corpus_reserved_end(cfg)
    pools, spans, dedup = data.select_documents(train, index, cfg, reserved_end=reserved_end)
    stream = {name: dict(span=list(spans[name]), sha256=u.digest(*pair)) for name, pair in pools.items()}
    stream['deduplication'] = dedup
    stream['reserved_end'] = reserved_end
    u.save(out / 'inputs.json', ledger)
    u.save(out / 'stream.json', stream)
    held_rows, held_index = pools['test']
    masks = data.test_masks(held_rows, groups, batch=cfg['batch'])
    counts = np.stack([masks[key].sum(1) for key in data.BUCKETS], axis=-1)
    line = np.arange(*spans['test'])

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
           torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
           gpu=torch.cuda.get_device_name(device), device=str(device), parameters='float32', autocast='bfloat16',
           tf32=False, deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']))
    base, optimizer, fingerprint = load_base(u, engine, cfg, ledger, original_sha)
    projection_rates = set_projection_rates(base, optimizer, cfg)
    assert base.span == data.SPAN and groups.shape == (base.vocab,)
    model = build_model(base, cfg).train()
    torch.manual_seed(cfg['seed'])
    adapters = adapter_optimizer(model, cfg['adapter_lr'])
    adapter_steps = [0] * base.depth if adapters is not None else []
    bank_steps = [0] * base.depth if 'path_grad' in cfg else None
    check_clocks(model, optimizer, adapters, 0, adapter_steps, bank_steps)
    before = layer_fingerprints(base, engine)
    refs = dict(inputs=ledger, stream_sha256=u.sha(out / 'stream.json'), base_fingerprint=fingerprint,
                parent_step=PARENT_STEPS, parent_tokens=PARENT_TOKENS)
    u.save(out / 'inputs.json', ledger)
    u.save(out / 'references.json', refs)
    held = ids(held_rows, device)
    training_groups = credit_groups(groups, device, cfg)
    totals = dict.fromkeys((*report.EXPOSURES, *PROBE_COUNTS), 0)
    by_layer = [dict.fromkeys(PROBE_COUNTS, 0) for _ in base.layers]
    trace, curves, sums, steps, checkpoints = [], [], [], [], {}
    cuda_seconds = update_wall_seconds = 0.
    end = cfg['mix'] + cfg['review']
    marks = set(cfg['eval_steps'])
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    with (out / 'progress.jsonl').open('x', buffering=1) as journal, event_writer(out) as events:
        def emit(event, **fields):
            text = json.dumps(dict(event=event, **fields), allow_nan=False)
            journal.write(text + '\n')
            print(text, flush=True)
            events.tb.flush()

        def assess(step):
            rows, measured, first = evaluate(model, held, cfg['batch'], masks, initial=step == 0)
            progress = dict(step=step, **totals, base_steps=PARENT_STEPS + step, adapter_steps=list(adapter_steps),
                            probe_by_layer=[dict(row) for row in by_layer],
                            update_cuda_seconds=cuda_seconds, update_wall_seconds=update_wall_seconds)
            if bank_steps is not None:
                progress['bank_steps'] = list(bank_steps)
            for bucket, row in enumerate(rows):
                assert row['n'] == int(counts[:, bucket].sum())
                np.testing.assert_allclose(row['nll_sum'], measured[:, bucket].sum(), atol=1e-10, rtol=1e-12)
                scalars = {key: value for key, value in progress.items() if key not in ('adapter_steps', 'probe_by_layer', 'bank_steps')}
                curves.append(dict(**scalars, **row, wall_seconds=perf_counter() - started))
                if row['nll'] is not None:
                    events.tb.add_scalar(f"validation/{row['bucket']}/nll", row['nll'], totals['answers'])
            sums.append(measured)
            steps.append(step)
            emit('eval', **progress, nll=rows[0]['nll'], n=rows[0]['n'])
            if step in (cfg['mix'], end):
                path = out / ('mix.pt' if step == cfg['mix'] else 'final.pt')
                checkpoint(path, model, optimizer, adapters, progress, cfg, refs, held[:cfg['batch'], :-1], first,
                           engine, telemetry)
                checkpoints[path.name] = u.sha(path)
            return progress

        progress = assess(0)
        for step, x, y, keep, exposure in data.updates(pools['train'][0], groups, cfg):
            begin, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            tick = perf_counter()
            begin.record()
            measured = update(model, optimizer, adapters, ids(x, device), ids(y, device),
                              torch.as_tensor(keep, device=device), step, cfg, adapter_steps, bank_steps,
                              groups=training_groups)
            finish.record()
            finish.synchronize()
            gpu = begin.elapsed_time(finish) / 1000
            wall = perf_counter() - tick
            cuda_seconds += gpu
            update_wall_seconds += wall
            for key, value in exposure.items():
                totals[key] += value
            for key in PROBE_COUNTS:
                totals[key] += measured[key]
                if measured['probe_layer'] is not None:
                    by_layer[measured['probe_layer']][key] += measured[key]
            row = dict(step=step, phase='mix' if step <= cfg['mix'] else 'review', **exposure, **measured,
                       **projection_rates,
                       **{f'{key}_total': value for key, value in totals.items()}, base_steps=PARENT_STEPS + step,
                       **{f'adapter_l{i}_steps': value for i, value in enumerate(adapter_steps)},
                       step_cuda_seconds=gpu, step_wall_seconds=wall,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            trace.append(row)
            log_update(events, row, cfg['lr'])
            if step == 1:
                emit('first_update', **row)
            if step in marks:
                progress = assess(step)
    assert steps == cfg['eval_steps'] and len(trace) == end
    assert totals['inputs'] == end * cfg['batch'] * data.SPAN
    after = layer_fingerprints(base, engine)
    assert all(before[key] != after[key] for key in before)
    check_clocks(model, optimizer, adapters, end, adapter_steps, bank_steps)
    report.write_csv(out / 'curves.csv', curves)
    report.write_csv(out / 'trace.csv', trace)
    np.savez_compressed(out / 'document_sums.npz', sums=np.stack(sums), counts=counts, line=line,
                        index=held_index, steps=steps, buckets=data.BUCKETS)
    budget = dict(**parameter_budget(model), probe_totals={key: totals[key] for key in PROBE_COUNTS},
                  probe_by_layer=by_layer, update_cuda_seconds=cuda_seconds,
                  update_wall_seconds=update_wall_seconds)
    u.save(out / 'budget.json', budget)
    u.save(out / 'finish.json', dict(progress=progress, checkpoints=checkpoints, checkpoint_reload_exact=True,
                                    base_blocks_before=before, base_blocks_after=after,
                                    wall_seconds=perf_counter() - started,
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                                    events=telemetry.check_events(out, end, totals['answers'])))
    settings = dict(config=cfg, balance=BALANCE, probe_coefficient=1., start_logits_exact=True,
                    base_lr='Same fixed continuation LR in every archived base group. Preserve AdamW state and weight decay.',
                    review='Only next-token supervision excludes tail targets. The model reads all original inputs.',
                    probe='Rotate layer each update and offset after each full layer cycle. Trials execute four routes at every scheduled site. The loss divides by all supervised probes before admission.',
                    evaluation='Native hard deployment without probes. Document sums follow the full seven sealed held buckets.',
                    timing='CUDA and wall update sums exclude evaluation, checkpointing and event logging. Memory peaks are cumulative across the run.',
                    budget='Nominal selected parameters count Top-2 FFN matrices and the routed K gain plus its gate. Actual probe exposures count executed route positions and upper-layer route positions.')
    if 'advantage_scale' in cfg:
        settings.update(advantage_coefficient=1., advantage_scale=cfg['advantage_scale'],
                        advantage_target='Observed private minus public target log probability. Gate predicts gain from prior-centered log odds. K retains mixture posterior credit with the gate detached.',
                        advantage_diagnostics='Means over valid probes before the confidence cut. Oracle and best predicted gains include public at zero. Uniform mixes all four answer probabilities equally.')
    if 'path_grad' in cfg:
        settings.update(path_grad=cfg['path_grad'], factual_credit='Hard deployed route in forward. CE and balance differentiate selected private gains, with an additional gate straight-through derivative in ste. The detached public prior gates writes at every prefix position, independent of its own label mask.',
                        adapter_clocks='Adapter steps count gate updates. Bank steps count updates of the private tensor. An admitted probe can update both.')
    if model.mode != 'standard' and 'reuse_gate' not in cfg:
        settings['gain_side'] = model.gain_side
    if model.gain_side in CONTENT_GAIN_SIDES:
        site = ('each source position’s projected V before causal SDPA' if model.gain_side == 'source_content'
                else 'each query position’s attention read after causal SDPA and before finish')
        settings['content_gain'] = (f'Multiply {site} channelwise by 1 + tanh(residual). '
                                    'Compute the multiplier in FP32 and cast it to the activation dtype. '
                                    'The residual uses the layer input after norm1. Q and K projections are native.')
    if model.mode == 'split':
        settings['route_top1_source'] = 'log_gate'
    if 'path_only' in cfg:
        settings.update(path_only=True, probe_coefficient=0.,
                        probe='One factual model forward per update. CE and balance train the native hard path and straight-through gate. No counterfactual trials.')
    if projection_rates:
        settings.update(base_lr='Fixed continuation LR with independent QK and V multipliers. Preserve AdamW state and weight decay.',
                        projection_rates=projection_rates, projection_scope=PROJECTION_SCOPE)
    if cfg.keys() & CREDIT_OPTIONS:
        settings.update(credit=credit_settings(cfg),
                        credit_definition='Groups 0 and 1 are common. Mix adds tail CE over all valid targets as denominator. Within-common review backpropagates conditional CE directly. Its logged correction is conditional minus native CE. Evaluation uses native CE.')
    if cfg.get('mix_credit') in e82_policy.METHODS:
        settings['policy_credit'] = e82_policy.settings(cfg)
        settings['credit_definition'] = settings['policy_credit']['objective']
    elif cfg.get('mix_credit') in ECHO_ADJUST_METHODS:
        settings['credit_definition'] = echo_adjust_definition(cfg['mix_credit'])
    elif cfg.get('mix_credit') in ECHO_CREDIT_METHODS:
        settings['credit_definition'] = echo_credit_definition(cfg['mix_credit'])
    elif cfg.get('mix_credit') in FIRST_E23_METHODS:
        settings['first_credit'] = first_e23_settings(cfg['mix_credit'])
    elif cfg.get('mix_credit') in FIRST_CREDIT_METHODS:
        settings['credit_definition'] += (
            ' First-tail credit applies only to supervised tail targets absent from the same document prefix '
            'through the current input. First_tail uses the full tail vocabulary. First_choice excludes '
            'tail types present in that prefix. Both add conditional CE to native CE with the full '
            'supervised denominator and apply only during mix.')
    if 'residual_rank' in cfg:
        settings.update(residual_rank=cfg['residual_rank'], budget=RESIDUAL_BUDGET)
    if 'transfer_method' in cfg:
        settings.update(transfer={key: cfg[key] for key in sorted(TRANSFER_OPTIONS)},
                        transfer_definition='Positive scores predict a loss decrease. Current scores use the current private K factors. Last scores approximate the effect of the most recent actual bank AdamW write under the current residual gradient. A bank without history skips teaching. Shuffle rolls last labels across documents at fixed positions. Gain is the batch sum of predicted scores for factual routes minus the scores for routes rolled across documents at fixed positions. These scores are predictions of transfer. Supervision fraction uses all input positions as its denominator.')
    if 'task_method' in cfg:
        settings.update(task={key: cfg[key] for key in sorted(TASK_OPTIONS)},
                        task_classes=e9_task.TASK_CLASSES,
                        task_definition='Mix-only query gate cross-entropy gives equal weight to present classes and layers. Shuffle rolls labels across documents at fixed positions. Deployment uses prefix features. Gate classification measures recognition of the labels. Expert function requires separate evidence. Continuous argmax is diagnostic and deployment uses tanh coefficients.')
    if 'write_method' in cfg:
        settings.update(write_method=cfg['write_method'], write_seed=e10_write.WRITE_SEED,
                        write_definition='Mix replaces private query A/B gradients with the selected conditional tail CE gradient. The denominator is all batch positions. Both arms draw an equal-count tail sample with an independent generator seeded by write_seed plus the one-based step. Native CE and balance define the logged objective. Gates use native clipping and private gradients use the substituted joint norm. Review uses native gradients.')
    if 'ffn_context' in cfg:
        context = cfg['ffn_context']
        zero_weights = FFN_PAIR_WIDTH * (base.depth - 1) * ROUTES if context == 'members' else 0
        settings.update(ffn_context=context, ffn_context_zero_weights=zero_weights,
                        ffn_context_definition='Each gate above layer zero receives the detached factual FFN Top-2 pair from the previous layer at the same position. Both arms append six gate inputs scaled by sqrt(dim/2). Members holds the two interaction inputs at zero. Pair uses complementary-pair contrasts. Both arms count the full dense gate in the parameter budget.')
    if 'exclude_query' in cfg:
        settings['query_exclusion'] = model.query_exclusion
    if 'mass_rule' in cfg:
        settings['mass_rule'] = mass_settings(cfg)
        settings['evaluation'] = 'Use the configured E16 rule on all seven sealed held buckets without probes.'
    if 'row_source' in cfg:
        settings['row_update'] = row_update_settings(cfg)
    if 'head_write' in cfg:
        head_write = head_write_settings(cfg, dim=base.dim, heads=base.heads)
        triggered = sum(row['head_write_active'] for row in trace)
        assert triggered == head_write['triggered_steps']
        settings['head_write'] = dict(head_write, triggered_steps=triggered)
    if 'reuse_gate' in cfg:
        settings['reuse_gate'] = reuse_gate_settings(cfg)
        settings['budget'] = ('Count one dense gate per layer at every position. Native FFNs execute all '
                              'expert matrix products. Attention uses one native causal read per layer.')
        settings['evaluation'] = 'Use the configured light gate at every layer on all seven sealed held buckets.'
    elif 'gate_signal' in cfg:
        settings['gate_signal'] = gate_signal_settings(cfg)
    if 'ffn_execution' in cfg:
        settings.update(ffn_execution=ffn_execution_settings(cfg), budget=selected_ffn_budget(cfg),
                        probe='One factual forward and one backward per update. No counterfactual trials.',
                        evaluation='Use selected expert dispatch on all seven sealed held buckets.')
    if 'router_credit' in cfg:
        settings.update(router_credit=router_credit_settings(cfg), probe=ROUTER_CREDIT_PROBE)
    if 'ffn_write' in cfg:
        settings['ffn_write'] = ffn_write_settings(cfg)
    if 'ffn_velocity' in cfg:
        settings['ffn_velocity'] = ffn_velocity_settings(cfg)
    if 'focus' in cfg:
        record = focus_settings(cfg, dim=base.dim, heads=base.heads)
        assert adapter_steps[record['layer']] == record['optimizer_steps']
        settings['focus'] = record
    if 'ffn_split' in cfg:
        settings['ffn_split'] = e86_split.settings(cfg, base.dim, base.experts)
    if 'credit_path' in cfg:
        settings['credit_path'] = e89_credit.settings(cfg)
    if 'q_fallback' in cfg:
        settings['q_fallback'] = e93_fallback.settings(cfg, base.dim)
    if 'detail_write' in cfg:
        assert e94_detail.axis_hashes(model.detail_axes) == model.detail_receipt['axis_sha256']
        settings['detail_write'] = e94_detail.settings(cfg, model.detail_receipt, base.hidden, base.dim, base.experts)
    if 'query_basis' in cfg:
        settings['query_basis'] = e95_signed.settings(cfg)
    u.save(out / 'settings.json', settings)
    for relative, item in ledger.items():
        root = u.ROOT / relative
        u.check_files(root, item['files'])
        assert u.sha(root / 'manifest.json') == item['manifest_sha256']
    for filename, digest in sources.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_e1_continuation', settings=settings, references=refs, sources=sources, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('config', type=Path)
    args = parser.parse_args(argv)
    return run(args.tag, args.config)


if __name__ == '__main__':
    main()
