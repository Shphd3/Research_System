"""Register analysis and immutable sources by phase. Re-run a phase only on new paths and ID."""
from assets import *
E=LINE/'experiments/08_common_tail_attention_overlap'
PANEL='data_common_tail_popqa_pair_panel_e01_20261210'
OLD='analysis_common_tail_v1_e01_20261210'
PRE='analysis_e01_evidence_gradient_20261214'
TOKEN='tokenizer_qwen3_0p6b_base_official_a5'
SMALL='model_qwen3_0p6b_base_official_a5'
BIG='model_qwen3_8b_base_shared_20261210'
A0='checkpoint_a0_baseline_37b_20261210'
NAT='data_e05_lexical_repeat_20261214'
STATIC='analysis_e05_qkv_bridge_20261214'
def source(v):return [CODE/k for k in v.split()]
def payload(v):
    out=[]
    for name in v.split():
        p=WORK/name
        assert p.exists(),p
        if p.is_file():out.append(p)
        else:out.extend(sorted(j for j in p.rglob('*') if j.is_file()))
    return out
if sys.argv[1]=='static':
    register(STATIC,'E05 六层位逐块及两种分母的配对实测','analysis','gradient_projection_and_contrast',
        [PANEL,OLD,PRE,TOKEN,SMALL,BIG,A0,'checkpoint_a0_baseline_19b_20261210','checkpoint_moe_baseline_exact_500m_20261031'],
        payload('stats2 static2 original_gram.csv inputs/static2.json'),
        source('env.sh history.py static.py statistics_bridge.py run_static.sh ../1214_evidence_gradient/panel.py'),
        dict(interface='A0 L7 0.5/19/37B token states, Qwen3-0.6B L19, Qwen3-8B L24/L28 zero-based. Per-query Q,K,V gradient Grams, full-vocab NLL and binary gap. Aggregate estimates stats2/a0_avg.csv. 128 public fit and 160 eval rows per target panel. 30 old rank checks. Empirical low-rank proxies only.',
             status='recomputed, not identified latent coordinates',resume='NOT_APPLICABLE'),
        E/'E05_v5_bridge/protocol.md')
if sys.argv[1]=='words':
    register('data_e07_chinese_fields_20261214','E07 32 条中文核验码检索的真实语言字段表','dataset','frozen_hidden_state_and_span_fields',
        [TOKEN,SMALL],payload('field2 inputs/field2.json'),
        source('word_features.py paired.py encode_words.sh ../1211_natural_retrieval/data.py'),
        dict(interface='Qwen3-0.6B Base L19 after block, FP32, 768 record strings and 1600 queries. Train-only PCA of literal surname and profession field reads. Fixed labels only in sampling, not in model input. Four disjoint text sets train/dev/test/paraphrase. NPZ read by word_task.py.',
            status='controlled retrieval; assumes visible field spans and query role',resume='NOT_APPLICABLE'),E/'E07_natural_bridge/protocol.md')
if sys.argv[1]=='warm':
    par=WORK/'wordsWarm1'
    decisions=json.load(open(par/'result.json'))
    register('checkpoint_e07_public_20261214','E07 中文检索公共分支的三种输入与开发门槛','checkpoint','pytorch_retrieval_head_family',
        ['data_e07_chinese_fields_20261214'],payload('wordsWarm1 wordsCheck1 wordsCheck2 fit_unit1'),
        source('word_task.py word_features.py code_events.py word_fit.py paired.py run_warm.sh'),
        dict(interface='Load model rows [q,k,v] and row selected by result.json. Torch model, AdamW optimizer and deterministic next query key/counter. width=96, dk=64, dv=32. These are retrieval heads. Check-only weights in smoke and wordsCheck directories never used in evaluation.',
          selected=decisions['primary'],members=decisions['all'],resume='Same word_task architecture. For comparison use accepted state with fresh SGD per protocol.',status='Public dev qualification only. See result.json for rejected conditions.'),E/'E07_natural_bridge/protocol.md')
if sys.argv[1]=='selection':
    register('analysis_e06_selection_20261214','E06 开发集网格和文档分割，不含独立评估结果','analysis','hyperparameter_grid',
        [SMALL,TOKEN,PANEL,OLD],payload('mixed1/index.json mixed1/chosen.json mixed1/search.csv'),
        source('mixed.py static.py paired.py run_mixed.sh'),dict(interface='14141 dev data, native first-token full CE, Qwen3 0.6B L19, 160 steps, 16 targets each. Only split/search reused in extension.',status='selection only',resume='NOT_APPLICABLE'),
        E/'E06_public_replay/mixed-extension.md')
if sys.argv[1]=='cards':
    register('data_e09_qwen_red_blue_20261214','E09 两条中文登记卡的二选一标签与 Qwen3 最后层精确缓存','dataset','last_layer_two_logit_counterfactual_cache',
        [TOKEN,SMALL],payload('cards1 inputs/cards1.json'),
        source('cards_data.py word_features.py paired.py run_cards_prep.sh ../1211_natural_retrieval/data.py'),
        dict(interface='Qwen3 0.6B Base L27 native GQA group 7, orthogonal 32D input basis fit on 384 train prompts. One visible selector and two colors. Paired teacher on surname task, sigmoid beta synthetic answer probability on 8 tails. Dev/test 192 prompts each. See verified.json.',
             status='Synthetic contexts only. Zero and finite displacement audited against the native parameterization.',resume='NOT_APPLICABLE'),
        E/'E09_native_cards/protocol.md')
