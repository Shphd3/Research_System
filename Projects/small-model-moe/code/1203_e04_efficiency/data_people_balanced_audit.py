"""Replay four-person closure panels directly from literal text and frozen token arrays."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import re

import numpy as np

from data_control_sources import RUN, read_json, write_json, write_rows
from data_cue import cue_pieces
from data_generate import Codec, digest
from data_panel import CODES, VARIANTS, filename
from data_person_generate import source_population
from data_single_audit import F1, F2, F2R, bag

ROOT = RUN / 'data_qwen_balanced_people'
ARCHIVE = RUN / 'data_qwen_fourpeople_local_two_code'
SPLITS = ('train', 'val', 'test', 'course_reserve1', 'course_reserve2')
FIRST = ('home', 'work')
SECOND = ('red', 'blue')


@lru_cache(maxsize=4096)
def parse_background(text):
    first, second, names = {}, {}, {}
    actor_order = {t: [] for t in FIRST}
    start = 0
    for line in text.splitlines():
        if match := F1.fullmatch(line):
            tag, actor, person, u = match.groups()
            assert (tag, actor) not in first and names.get(actor, person) == person
            first[tag, actor] = (u, (start + match.start(4), start + match.end(4)))
            names[actor] = person
            actor_order[tag].append(actor)
        elif match := F2.fullmatch(line):
            tag, u, answer = match.groups()
            assert (tag, u) not in second
            second[tag, u] = (answer, (start + match.start(3), start + match.end(3)))
        elif match := F2R.fullmatch(line):
            answer, u, tag = match.groups()
            assert (tag, u) not in second
            second[tag, u] = (answer, (start + match.start(1), start + match.end(1)))
        else:
            assert line.startswith('~ ')
        start += len(line) + 1
    assert len(first) == len(second) == 8 and len(names) == len(set(names.values())) == 4
    actors = tuple(sorted(names))
    entities = {u for u, _ in first.values()}
    choices = {a for a, _ in second.values()}
    assert len(entities) == len(choices) == 4 and choices <= set(CODES)
    for t in FIRST:
        assert {first[t, a][0] for a in actors} == entities
    for t in SECOND:
        assert {second[t, u][0] for u in entities} == choices
    words = Counter(re.findall(r'\b[A-Za-z]+\b', text))
    assert all(words[alias] == words[person] == 2 for alias, person in names.items())
    assert all(words[v] == 2 for v in choices)
    neutral = '\n'.join(line for line in text.splitlines() if line.startswith('~ '))
    neutral_words = set(re.findall(r'\b[A-Za-z]+\b', neutral))
    assert not neutral_words.intersection(actors) and not neutral_words.intersection(names.values())
    results = {}
    for actor in actors:
        paths, middle, spans = [], [], []
        for ft, st in product(FIRST, SECOND):
            u, span1 = first[ft, actor]
            y, span2 = second[st, u]
            middle.append(u)
            paths.append(y)
            spans.append((span1, span2))
        assert set(paths) == choices
        results[actor] = (middle, paths, spans)
    return results, actor_order


def solve(text):
    prefix, suffix = text.split('\n? ')
    q, end = suffix.splitlines()
    assert end == 'Answer:'
    tokens = re.findall(r'[A-Za-z]+', q)
    actor, = (w for w in tokens if w.isupper())
    fc, = (w for w in tokens if w in ('vk', 'zf'))
    sc, = (w for w in tokens if w in ('xj', 'qp'))
    assert set(tokens) == {actor, fc, sc} and not set(tokens).intersection(CODES)
    family = 2 * int(fc == 'zf') + int(sc == 'qp')
    results, order = parse_background(prefix)
    middles, paths, spans = results[actor]
    assert len({v[0][family] for v in results.values()}) == 4
    assert len({v[1][family] for v in results.values()}) == 4
    return family, actor, middles[family], paths, spans[family], q, order[FIRST[family // 2]]


def audit(split):
    codec = Codec()
    long = split in ('val', 'test')
    variants = VARIANTS if long else ('orig', 'key_edit')
    with (ROOT / (split + '.jsonl')).open() as fp:
        docs = [json.loads(line) for line in fp]
    masked, outcomes, token_stats, worlds, bags, heuristic = [], [], [], {}, {}, []
    for i, doc in enumerate(docs):
        assert doc['row_id'] == i
        if split == 'val':
            assert doc['partition'] == ('calibration' if i < 1024 else 'validation')
        body = bag(doc)
        cid = doc['closure_id']
        assert bags.setdefault(body, cid) == cid
        worlds.setdefault((doc['partition'], cid), set()).add((doc['closure_state'], doc['query_alias']))
        assert cue_pieces(codec.tok, '? ' + doc['question'] + '\nAnswer:', (*doc['cue_parts'], doc['query_alias'])) == [
            codec.ids(' ' + w) for w in (*doc['cue_parts'], doc['query_alias'])]
    assert len(bags) * 16 == len(docs) and all(len(cell) == 16 for cell in worlds.values())
    short = {}
    for variant in variants:
        for dist in ((0, 128, 256) if long else (0,)):
            with np.load(ROOT / filename(split, variant, dist)) as packed:
                a = dict(packed)
            ids, lengths = a['input_ids'], a['lengths']
            if not dist:
                short[variant] = a
            else:
                assert np.array_equal(lengths, short[variant]['lengths'] + dist)
                for k in a.keys() - {'input_ids', 'lengths'}:
                    assert np.array_equal(a[k], short[variant][k]), k
            background, question, only, hist = defaultdict(dict), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
            counters, prompts = defaultdict(Counter), set()
            for base in range(0, len(docs), 64):
                batch, calc = [], []
                for i, doc in enumerate(docs[base:base+64], base):
                    scope = doc['partition']
                    rec = doc['versions'][variant]
                    text = rec['text']
                    assert sha256(text.encode()).hexdigest() == rec['fingerprint']
                    prefix, tail = text.split('\n? ')
                    if dist:
                        prefix += '\n' + '\n'.join(doc['filler'][:dist // 8])
                    text = prefix + '\n? ' + tail
                    family, actor, middle, paths, spans, q, order = solve(text)
                    y = paths[family]
                    assert actor == doc['query_alias'] and doc['aliases'][doc['query_actor']] == actor
                    assert (q, middle, y, paths) == (rec['question'], rec['u'], rec['answer'], rec['all_paths'])
                    assert int(a['row_id'][i]) == i and a['closure_state'][i] == doc['closure_state'] and a['closure_id'][i] == doc['closure_index']
                    assert a['world_id'][i] == doc['world_index'] and a['query_actor'][i] == doc['query_actor']
                    assert a['family_id'][i] == family and a['u_ids'][i] == codec.one(' ' + middle)
                    assert a['answer_ids'][i] == codec.one(' ' + y) and a['path_answer_ids'][i].tolist() == [codec.one(' ' + x) for x in paths]
                    choices = tuple(doc['choices'])
                    assert set(paths) == set(choices) and choices[a['labels'][i]] == y
                    assert a['choices'][i].tolist() == [codec.one(' ' + x) for x in choices]
                    key = (scope, family, sha256(prefix.encode()).digest())
                    bucket = background[key]
                    assert actor not in bucket
                    bucket[actor] = (middle, y, doc['closure_id'])
                    question[scope, q, choices][y] += 1
                    only[scope, q][y] += 1
                    hist[scope, family][y] += 1
                    # Any background-only tie break is fixed across four queried people.
                    h = counters[scope]
                    h['first_matching_file_alias_hits'] += actor == order[0]
                    h['last_matching_file_alias_hits'] += actor == order[-1]
                    h['alphabetical_tie_break_hits'] += actor == min(order)
                    h['fixed_slot_as_candidate_index_hits'] += choices[order.index(actor)] == y
                    h['rows'] += 1
                    if not dist and variant == 'orig':
                        heuristic.append((scope, family, len(q), order.index(actor), int(a['labels'][i]), doc['closure_id']))
                    fingerprint = sha256(text.encode()).digest()
                    assert fingerprint not in prompts
                    prompts.add(fingerprint)
                    batch.append(text)
                    calc.append(spans)
                for i, (en, spans) in enumerate(zip(codec.tok.encode_batch(batch, add_special_tokens=False), calc), base):
                    assert en.ids == ids[i, :lengths[i]].tolist()
                    idx = a['evidence_pos'][i]
                    assert [en.ids[k] for k in idx] == [a['u_ids'][i], a['answer_ids'][i]]
                    for k, (beg, end) in zip(idx, spans):
                        x, y = en.offsets[k]
                        assert x <= beg and y == end
            for key, cell in background.items():
                assert len(cell) == len({v[0] for v in cell.values()}) == len({v[1] for v in cell.values()}) == 4
                assert len({v[2] for v in cell.values()}) == 1
            for (scope, q, choices), tally in question.items():
                assert set(tally) == set(choices) and len(set(tally.values())) == 1
            for scope, h in counters.items():
                n = h['rows']
                assert all(4 * h[k] == n for k in ('first_matching_file_alias_hits', 'last_matching_file_alias_hits', 'alphabetical_tie_break_hits'))
                qcells = [v for k, v in question.items() if k[0] == scope]
                cells = [v for k, v in only.items() if k[0] == scope]
                bcount = sum(k[0] == scope for k in background)
                assert 4 * bcount == n
                bestq = sum(max(v.values()) for v in qcells)
                assert bestq == bcount
                masked.append(dict(partition=scope, variant=variant, added_tokens=dist, rows=n, exact_backgrounds=bcount,
                    unique_decoders_upper_hits=bcount, background_and_family_bayes=bcount/n,
                    exact_question_candidate_cells=len(qcells), exact_question_candidate_bayes_hits=bestq,
                    question_and_choice_bayes=bestq/n, question_global_vocabulary_bayes=sum(max(v.values()) for v in cells)/n,
                    global_answers_observed=len(set().union(*(v.keys() for k, v in hist.items() if k[0] == scope)))))
                outcomes.append(dict(partition=scope, variant=variant, added_tokens=dist, **h))
                token_stats.append(dict(split=scope, variant=variant, distance=dist, tokenized_inputs=n, independently_decoded_person_paths=16*n, gold_spans=2*n))
    o, k = short['orig'], short['key_edit']
    delta = o['input_ids'] != k['input_ids']
    assert np.all(delta.sum(1) == 2) and np.array_equal(np.sort(o['input_ids'],1), np.sort(k['input_ids'],1))
    assert np.all(o['answer_ids'] != k['answer_ids']) and np.array_equal(o['u_ids'], k['u_ids'])
    r = np.arange(len(docs))
    kp = np.where(delta)[1].reshape(len(docs),2)
    assert np.array_equal(kp, k['edit_pos']) and np.array_equal(o['input_ids'][r,k['complementary_edit_pos']], k['answer_ids'])
    if long:
        other = o['input_ids'] != short['irrel_edit']['input_ids']
        aligned = short['matched_ctrl_orig']['input_ids'] != short['matched_ctrl_edit']['input_ids']
        assert (other.sum(1) == 2).all() and np.array_equal(aligned, delta)
        assert (np.abs(kp - np.where(other)[1].reshape(-1, 2)) == 2).all()
        for v in ('irrel_edit','matched_ctrl_orig','matched_ctrl_edit'):
            assert np.array_equal(o['answer_ids'], short[v]['answer_ids'])
            assert np.array_equal(np.sort(o['input_ids'],1), np.sort(short[v]['input_ids'],1))
    print(split, len(docs), len(bags), 'closures', sum(row['tokenized_inputs'] for row in token_stats), 'retokenized', flush=True)
    return masked, outcomes, token_stats, list(bags), heuristic


def main():
    manifest = read_json(ROOT / 'data_manifest.json')
    assert manifest['ordinary_key_edit_tokens'] == 2
    assert all(digest(ROOT / k) == v for k, v in manifest['file_sha256'].items())
    with ProcessPoolExecutor(max_workers=5) as pool:
        outputs = list(pool.map(audit, SPLITS))
    bounds, baseline, coordinates, rank = [], [], [], []
    prior = source_population()[2]
    for source, splits in [(ARCHIVE, SPLITS), (RUN/'data_qwen_person_audit', ('calibration','confirmation'))]:
        for split in splits:
            with (source / (split+'.jsonl')).open() as f:
                for line in f:
                    prior.add(bag(json.loads(line)))
    namesets = {}
    for split, (bounds_, base_, coords_, bags, rank_) in zip(SPLITS, outputs):
        assert len(bags) == len(set(bags)) and not prior.intersection(bags)
        assert all(not set(bags).intersection(old) for old in namesets.values())
        namesets[split] = set(bags)
        bounds.extend(bounds_)
        baseline.extend(base_)
        coordinates.extend(coords_)
        rank.extend(rank_)
    # Learn a role-position-only lookup on training; no identities or fact values.
    training = defaultdict(Counter)
    for scope, family, qlen, pos, y, cid in rank:
        if scope == 'train':
            training[family, qlen, pos][y] += 1
    fitted = {k: max(range(4), key=lambda label: (tally[label], -label)) for k, tally in training.items()}
    counted = defaultdict(Counter)
    for scope, family, qlen, pos, y, cid in rank:
        counted[scope]['hits'] += fitted.get((family, qlen, pos), 0) == y
        counted[scope]['n'] += 1
    rank_rows = [dict(partition=k, hits=v['hits'], rows=v['n'], accuracy=v['hits']/v['n']) for k,v in counted.items()]
    write_rows(ROOT/'two_mask_bayes.csv', bounds)
    write_rows(ROOT/'first_role_and_order.csv', baseline)
    write_rows(ROOT/'trained_role_position_baseline.csv', rank_rows)
    write_rows(ROOT/'independent_token_replay.csv', coordinates)
    specs = {}
    for b in bounds:
        if b['variant']=='orig' and not b['added_tokens']:
            specs[b['partition']] = dict(rows=b['rows'], table_states=b['exact_backgrounds'], independent_closures=b['rows']//16, observed_codes=b['global_answers_observed'])
    total = sum(x['tokenized_inputs'] for x in coordinates)
    paired = sum(x['tokenized_inputs'] for x in coordinates if x['variant']=='matched_ctrl_edit')
    slim = dict(verified=True, data_manifest_sha256=digest(ROOT/'data_manifest.json'), manifest=str(ROOT/'data_manifest.json'),
        structure_audit=str(ROOT/'data_audit.json'), split_counts=specs, key_changed_tokens=2,
        sorted_token_bag_equal=True, remote_control_max_gap_tokens=2, mirror_max_gap_tokens=0,
        mirror_compared_token_coordinates=2*paired, independently_retokenized=total, all_route_compositions=16*total,
        bayes_background_plus_family=0.25, bayes_literally_identical_question_plus_ordered_choices=0.25,
        full_audit_cells=len(bounds), split_overlap=0, older_panel_overlap=0,
        units='closure_id groups the four selected-table states and four query actors; world_id means one visible state',
        two_bayes_proofs=str(ROOT/'two_mask_bayes.csv'), coordinate_audit=str(ROOT/'independent_token_replay.csv'))
    write_json(ROOT/'data_audit.json', slim)
    render_cases()
    lines=['# 四人闭包面板独立验收',
        f'共有 {total:,} 条完整输入通过实际 Qwen 分词器逐词元核对。每个相同顺序的可见背景和给定规则族下，四个真实人物各被问一次，四位的中间实体和末端代码各不相同。只给背景与族，最优成绩在 {len(bounds)} 个划分、编辑、距离格中逐格均为 25%。只给原封不动的问句及有序候选，逐格最优也都是 25%。',
        '两条末端表上的四条路径都可查到合法代码；条件内同一人物沿四条路线获得四个不同结果。关键改动只交换当前文件的目标与另一条记录，共两个单词元。固定底稿的无关交换与两个关键位置分别相差两词元；镜像无关交换的每个位置完全相同。每个对照保留全文词元计数。',
        '同一底稿先枚举两对可交换代码的四个状态，然后每个状态轮流询问四人，共16行。原题、关键交换、两种位置对照都重新核验不可只用背景猜到人物。训练16,000题对应1,000个独立闭包，校准和独立验证分别1,024题、64个闭包，测试4,096题、256个闭包，两份备用各256题、16个闭包。不同划分的实体集合完全独立。统计重抽样和唯一背景曝光均应计 closure_id；world_id 可描述具体可见状态。',
        '四个真实别名及姓名在原距和长距的完整背景中各出现两次。中性记录及长距填充完全不含其中任一姓名或别名。按对应文件第一位、最后一位或字母排序猜查询人，分别恰对四分之一。另将问法长度、族及被询问者在所选第一张表中的行序作为输入，训练预测候选索引，独立测试正确率为 '+format(counted['test']['hits']/counted['test']['n'],'.2%')+'。',
        '主训练、校准、独立验证和盲测均覆盖16个真实单词元代码；小规模备用各覆盖8个代码，每题仍有4个等机会选项。基础三人版本在移去问句后，若人物等概率查询，可见档案只会产生三个金标，机会界是三分之一。本版严格四人实现四分之一。',
        '[逐格双重25%证明](two_mask_bayes.csv) · [第一跳位置启发式](first_role_and_order.csv) · [训练后位置启发式](trained_role_position_baseline.csv) · [逐词元重放](independent_token_replay.csv) · [原文案例](sample_cases.md)']
    (ROOT/'data_audit.md').write_text('\n\n'.join(lines)+'\n')
    receipt=dict(slim,structure_audit_sha256=digest(ROOT/'data_audit.json'),two_mask_csv_sha256=digest(ROOT/'two_mask_bayes.csv'))
    write_json(RUN/'receipts/clean_panel_verified.json',receipt)
    print(receipt,flush=True)


def render_cases():
    selected = {v['row_id'] for v in read_json(ROOT/'case_selection.json')['cases']}
    lines=['# 四族逐字原文及换人结果','']
    with (ROOT/'test.jsonl').open() as f:
        for i, line in enumerate(f):
            if i not in selected:
                continue
            d=json.loads(line)
            doc=d['versions']['orig']
            pre,tail=doc['text'].split('\n? ')
            parsed,_=parse_background(pre)
            lines.extend([f"## {d['id']} · F{d['family_id']} · {d['world_id']}",'','\n'.join(['```text',doc['text'],'```']),'',
                '| 查询人物 | 第一跳中间实体 | 原题答案 |','|---|---|---|'])
            for alias, (us,ys,_) in parsed.items():
                lines.append(f"| {alias} | {us[d['family_id']]} | {ys[d['family_id']]} |")
            for v,ref in [('key_edit','orig'),('irrel_edit','orig'),('matched_ctrl_edit','matched_ctrl_orig')]:
                before=d['versions'][ref];after=d['versions'][v]
                lhs=before['text'].splitlines();rhs=after['text'].splitlines()
                lines.extend(['',f"**{v}**　末端输出 {before['answer']} → {after['answer']}，实际词元位置 {after['edit_pos']}。",''])
                for l,r in zip(lhs,rhs):
                    if l!=r:lines.append(f'- `{l}` → `{r}`')
            lines.append('')
    (ROOT/'sample_cases.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
