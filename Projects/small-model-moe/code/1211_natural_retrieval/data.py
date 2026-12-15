"""32-record retrieval generator and immutable frozen feature tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


SURNAMES = ("张", "李", "王", "赵")
JOBS = (
    ("外科医生", "外科医师", "从事外科诊疗工作的医生"),
    ("钢琴演奏家", "钢琴家", "从事钢琴演奏的音乐人"),
    ("建筑师", "建筑设计师", "从事建筑设计的专业人士"),
    ("小学教师", "小学老师", "从事小学教学的教师"),
    ("列车司机", "火车司机", "驾驶列车的司机"),
    ("园艺师", "园艺技师", "从事园艺养护的技术人员"),
    ("潜水教练", "水肺潜水教练", "指导水肺潜水的教练"),
    ("文物修复师", "文物修护师", "从事文物修复的技术人员"),
    ("航拍摄影师", "航空摄影师", "从事空中摄影的摄影师"),
    ("钟表维修师", "钟表修理师", "从事钟表维修的技师"),
    ("气象观测员", "气象观测人员", "从事天气观测的人员"),
    ("字幕翻译员", "字幕译者", "从事影视字幕翻译的人员"),
)
JOB_NAMES = tuple(x[0] for x in JOBS)
SPLITS = ("train", "dev", "test", "paraphrase")
P_JOB = (lambda ranks: ranks / ranks.sum())(1.0 / np.arange(1, 13, dtype=np.float64))
TEMPS = {
    "train": (
        ("这位人员姓{s}，职业是{p}", "这位人员的职业是{p}，姓{s}",
         "登记的姓氏是{s}，该人员是一名{p}", "一名{p}，其姓氏是{s}"),
        ("请返回核验码，查找唯一姓{s}的人", "查询核验码：只按姓氏查找，目标姓{s}",
         "请找出唯一姓{s}的人员并返回核验码", "我需要核验码，对象的姓氏是{s}"),
        ("参考姓氏是{s}，姓氏不作筛选。请返回唯一一位{p}的核验码",
         "需要核验码。记录的参考姓氏是{s}，请仅按职业查找{p}",
         "姓{s}仅供参考。请找出唯一一位{p}，并给出核验码",
         "请取核验码。忽略参考姓氏{s}，目标的职业是{p}"),
        ("请返回同时姓{s}且职业是{p}的人员的核验码",
         "需要核验码，只选姓{s}并且是一名{p}的人",
         "请找出职业为{p}且姓{s}的人，给出其核验码",
         "查询核验码，两个条件都必须满足：姓氏{s}，职业{p}"),
    ),
    "dev": (
        ("此人的姓氏为{s}，职业为{p}", "职业为{p}的登记人员姓{s}",
         "人员信息显示姓{s}，是一位{p}", "名单中的{p}，登记姓氏为{s}"),
        ("请在名单里找姓{s}的唯一一人，返回核验码",
         "返回这一人的核验码：他或她姓{s}", "按姓氏提取核验码，姓氏为{s}",
         "核验码对应的人员只需满足一项条件，即姓{s}"),
        ("参考姓氏{s}不参与检索。请按职业定位{p}，返回核验码",
         "提取核验码。参考姓氏为{s}，实际只用职业检索，找{p}",
         "唯一所需条件是职业为{p}；参考姓氏{s}不作限制。请返回核验码",
         "请查询{p}的核验码。姓氏{s}只是参考，不能作为筛选项"),
        ("找出姓{s}并从事{p}这一职业的人员，提供核验码",
         "按两项条件提取核验码，姓氏为{s}，职业为{p}",
         "核验码须来自同时符合职业{p}和姓氏{s}的记录",
         "请选中同时满足下列条件的人员的核验码：姓{s}，是一名{p}"),
    ),
    "test": (
        ("该人员以{p}为职业，登记姓氏是{s}", "人员登记：姓氏{s}，职业{p}",
         "姓{s}的是一位{p}", "这名{p}的姓氏为{s}"),
        ("按姓氏筛选并取核验码，唯一的条件是姓{s}",
         "请给出核验码，指向姓氏为{s}的那个人", "在这些人员中定位姓{s}者，答案填核验码",
         "目标人员的姓氏为{s}，请查得其核验码"),
        ("说明中的姓氏{s}只作参考。请取职业为{p}的记录的核验码",
         "请拿到核验码。职业条件是{p}，参考姓氏{s}一律忽略",
         "参考姓氏{s}无需匹配。请找名单中的{p}并返回核验码",
         "请按职业返回{p}的核验码。列出的参考姓氏是{s}，它不是筛选条件"),
        ("姓氏{s}和职业{p}两项都满足才可选，返回该人的核验码",
         "请找同时具有职业{p}和姓氏{s}的人员，读取核验码",
         "请查核验码。所选人员必须既姓{s}又是一位{p}",
         "请用联合条件查询核验码：职业属于{p}，并且姓{s}"),
    ),
    "paraphrase": (
        ("登记人员姓{s}，谋生的职业为{p}", "该人是一位{p}，姓氏记作{s}",
         "人员简记：{p}，姓氏{s}", "此人姓{s}，工作性质为担任{p}"),
        ("结果填核验码。筛查姓氏只认{s}", "请把姓{s}的那位人员所附的核验码交回",
         "仅凭姓氏定位，请提供姓{s}那人的核验码", "只查姓氏为{s}的人员，其核验码是什么"),
        ("姓氏栏的参考信息是{s}，实际检索请舍弃它。需要{p}的核验码",
         "职业才是检索条件，找到{p}并读出核验码，附带的{s}姓参考不作要求",
         "请提取核验码。记录须属{p}，无须姓{s}",
         "请寻找职业为{p}的人员。无论是否姓{s}，返回符合职业的人的核验码"),
        ("核验码要来自姓{s}且做{p}的人，请用两项交叉核验",
         "核验码对应的人既是一位{p}，姓氏又是{s}，请返回代码",
         "用姓氏{s}和职业{p}共同缩小选择范围，输出唯一合格者的核验码",
         "两项均需核实：姓氏{s}，工作是{p}。取符合者的核验码"),
    ),
}


def rendered_tables(width=1024):
    """Build text and same-width orthogonal tables with deterministic row IDs."""
    record_text, query_text, record_meta, query_meta = [], [], [], []
    records = np.empty((4, 4, 12, 4), dtype=np.int64)
    queries = np.empty((4, 3, 4, 12, 4), dtype=np.int64)
    for si, split in enumerate(SPLITS):
        for s in range(4):
            for p in range(12):
                for template, fmt in enumerate(TEMPS[split][0]):
                    # Keep one canonical presentation in each split. Other forms
                    # expose alternate job names; the paraphrase split uses both.
                    alias = template // 2 if split != "paraphrase" else 1 + template // 2
                    values = {"s": SURNAMES[s], "p": JOBS[p][alias]}
                    text = fmt.format(**values)
                    _validate_text(text, s, p, values["p"])
                    records[si, s, p, template] = len(record_text)
                    record_text.append(text)
                    record_meta.append((split, s, p, template, values["p"]))
            for kind in range(3):
                for p in (range(12) if kind else (-1,)):
                    for template, fmt in enumerate(TEMPS[split][kind + 1]):
                        alias = template // 2 if split != "paraphrase" else 1 + template // 2
                        job = JOBS[p][alias] if kind else ""
                        text = fmt.format(s=SURNAMES[s], p=job)
                        _validate_text(text, s, p, job)
                        queries[si, kind, s, p if kind else slice(None), template] = len(query_text)
                        query_text.append(text)
                        query_meta.append((split, kind, s, p, template, job))
    if len(set(record_text)) != len(record_text) or len(set(query_text)) != len(query_text):
        raise ValueError("A rendered string is shared across templates or splits")
    x = np.zeros((len(record_text), width), dtype=np.float32)
    q = np.zeros((len(query_text), width), dtype=np.float32)
    for i, (_, s, p, _, _) in enumerate(record_meta):
        x[i, [s, 4 + p, 16 + 12*s + p]] = np.sqrt(width / 3)
    for i, (_, kind, s, p, _, _) in enumerate(query_meta):
        active = ([64, s], [65, 4+p, 67+s], [66, 16+12*s+p])[kind]
        q[i, active] = np.sqrt(width / len(active))
    return record_text, query_text, record_meta, query_meta, records, queries, x, q


def _validate_text(text, surname, job, surface):
    if [s for s in SURNAMES if s in text] != [SURNAMES[surname]]:
        raise ValueError(f"Surname rendered incorrectly: {text}")
    matches = [i for i, choices in enumerate(JOBS) if any(choice in text for choice in choices)]
    if matches != ([job] if job >= 0 else []) or (surface and text.count(surface) != 1):
        raise ValueError(f"Occupation rendered incorrectly: {text}")


class FeatureCache:
    """Read one frozen representation. All lookup IDs are global across splits."""

    def __init__(self, data_dir, representation="natural", device="cuda"):
        if representation not in {"natural", "orthogonal"}:
            raise ValueError(representation)
        self.device = torch.device(device)
        with np.load(Path(data_dir) / "features.npz") as arrays:
            self.records = torch.from_numpy(arrays[f"{representation}_records"]).to(self.device)
            self.queries = torch.from_numpy(arrays[f"{representation}_queries"]).to(self.device)
            self.record_ids = dict(zip(SPLITS, arrays["record_ids"]))
            self.query_ids = dict(zip(SPLITS, arrays["query_ids"]))
            self.job_record_tokens = arrays["job_record_tokens"]
            self.record_tokens = arrays["record_tokens"]
            self.job_query_tokens = arrays["job_query_tokens"]
            self.query_tokens = arrays["query_tokens"]
        self.width = self.records.shape[1]


class Generator:
    """Deterministic per-(split,seed) streams for codes and examples."""

    def __init__(self, cache, split="train", seed=0):
        si = SPLITS.index(split)
        self.cache = cache
        self.split = split
        self.record_ids = cache.record_ids[split]
        self.query_ids = cache.query_ids[split]
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 121132, si, 0]))
        self.code_rng = np.random.default_rng(np.random.SeedSequence([seed, 121132, si, 1]))
        self.count_kind = np.zeros(3, dtype=np.int64)
        self.count_job = np.zeros((3, 12), dtype=np.int64)
        self.count_candidate_job = np.zeros(12, dtype=np.int64)
        self.count_pos = np.zeros(32, dtype=np.int64)
        self.count_record_ids = np.zeros(len(cache.records), dtype=np.int64)
        self.count_query_ids = np.zeros(len(cache.queries), dtype=np.int64)
        self.count_collisions = 0
        self.count_collision_queries = 0

    def batch(self, batch_size, tail_fraction=0.05, balanced=False, *, materialize=True):
        if batch_size <= 0 or not 0 <= tail_fraction <= 1:
            raise ValueError((batch_size, tail_fraction))
        rng = self.rng
        n = batch_size
        if balanced:
            n_tail = round(n * tail_fraction)
            kind = np.repeat([0, 1, 2], [n-n_tail, n_tail//2, n_tail-n_tail//2])
            rng.shuffle(kind)
        else:
            kind = np.where(rng.random(n) < tail_fraction, rng.integers(1, 3, n), 0)
        surname = rng.integers(0, 4, n)
        job = rng.choice(12, size=n, p=P_JOB)
        return self._make(kind, surname, job, materialize)

    def group_batch(self, n, kind, job=None, surname=None, *, materialize=True):
        if n <= 0 or kind not in (0, 1, 2):
            raise ValueError((n, kind))
        if surname is None:
            surnames = np.arange(n) % 4
            self.rng.shuffle(surnames)
        else:
            surnames = np.full(n, surname, dtype=np.int64)
        jobs = self.rng.choice(12, size=n, p=P_JOB) if job is None else np.full(n, job, dtype=np.int64)
        return self._make(np.full(n, kind, dtype=np.int64), surnames, jobs, materialize)

    def _make(self, kind, surname, job, materialize):
        rng, n = self.rng, len(kind)
        common = kind == 0
        interfere = kind == 1
        assist = kind == 2
        # Build constrained matching counts before hiding the target slot.
        rec_s = rng.integers(0, 3, (n, 32))
        rec_s += rec_s >= surname[:, None]
        rec_s[common | assist, 0] = surname[common | assist]
        rec_s[interfere, 1:5] = surname[interfere, None]
        rec_s[assist, 1:4] = surname[assist, None]
        rec_p = rng.integers(0, 11, (n, 32))
        rec_p += rec_p >= job[:, None]
        rec_p[common] = rng.integers(0, 12, (common.sum(), 32))
        rec_p[~common, 0] = job[~common]
        rec_p[assist, 4:7] = job[assist, None]
        perm = rng.permuted(np.tile(np.arange(32), (n, 1)), axis=1)
        y = (perm == 0).argmax(axis=1)
        rec_s, rec_p = (np.take_along_axis(ids, perm, axis=1) for ids in (rec_s, rec_p))
        rid = self.record_ids[rec_s, rec_p, rng.integers(0, 4, (n, 32))]
        qid = self.query_ids[kind, surname, job, rng.integers(0, 4, n)]
        bits = self.code_rng.integers(0, 2, (n, 32, 32), dtype=np.int8)
        packed = np.packbits(bits, axis=-1).view(np.uint32).reshape(n, 32)
        ordered = np.sort(packed, axis=-1)
        collisions = ordered[:, 1:] == ordered[:, :-1]
        self.count_collisions += int(collisions.sum())
        self.count_collision_queries += int(collisions.any(axis=1).sum())
        self.count_kind += np.bincount(kind, minlength=3)
        self.count_job += np.bincount(12*kind + job, minlength=36).reshape(3, 12)
        self.count_candidate_job += np.bincount(rec_p.flat, minlength=12)
        self.count_pos += np.bincount(y, minlength=32)
        self.count_record_ids += np.bincount(rid.flat, minlength=len(self.cache.records))
        self.count_query_ids += np.bincount(qid, minlength=len(self.cache.queries))
        d = self.cache.device
        group = np.where(common, surname, 4 + 2*job + (kind-1))
        arrays = dict(rid=rid, qid=qid, y=y, kind=kind, job=np.where(common, -1, job),
                      surname=surname, group=group, z=2*bits-1, rec_s=rec_s, rec_p=rec_p)
        batch = {key: torch.from_numpy(v).to(d, dtype=torch.float32 if key == "z" else None)
                 for key, v in arrays.items()}
        if materialize:
            batch["q"], batch["x"] = self.cache.queries[batch["qid"]], self.cache.records[batch["rid"]]
        return batch

    def statistics(self):
        cache = self.cache
        rec_tokens = int(self.count_record_ids @ cache.record_tokens)
        q_tokens = int(self.count_query_ids @ cache.query_tokens)
        occ_rec = (self.count_record_ids @ cache.job_record_tokens).tolist()
        occ_q = (self.count_query_ids @ cache.job_query_tokens).tolist()
        return {
            "queries_by_kind": self.count_kind.tolist(),
            "target_occupations_by_kind": [None, *self.count_job[1:].tolist()],
            "candidate_occupations": dict(zip(JOB_NAMES, self.count_candidate_job.tolist())),
            "target_position_histogram": self.count_pos.tolist(),
            "code_duplicates_in_context": self.count_collisions,
            "queries_with_in_context_duplicates": self.count_collision_queries,
            "records_text_tokens": rec_tokens,
            "query_text_tokens": q_tokens,
            "occupation_record_tokens": dict(zip(JOB_NAMES, occ_rec)),
            "occupation_query_tokens": dict(zip(JOB_NAMES, occ_q)),
            "context_occupation_token_frequency": dict(zip(
                JOB_NAMES, (np.asarray(occ_rec)/max(rec_tokens, 1)).tolist()
            )),
        }


def _lexical_counts(tokenizer, texts, fields):
    encoded = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
    raw_counts, lengths = np.zeros((len(texts), 12), dtype=np.int64), []
    for row, (text, field, spans) in enumerate(zip(texts, fields, encoded["offset_mapping"])):
        job, surface = field
        lengths.append(len(spans))
        if job >= 0:
            begin = text.index(surface)
            end = begin+len(surface)
            raw_counts[row, job] = sum(left < end and right > begin for left, right in spans)
    return raw_counts, np.asarray(lengths)


@torch.inference_mode()
def encode_tables(model_dir, layer, record_text, query_text, batch_size):
    from transformers import AutoTokenizer, __version__ as transformers_version

    reuse = Path(__file__).resolve().parents[1] / "1210_frozen_context_kv"
    sys.path.insert(0, str(reuse))
    from native import load_model

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    tokenizer.padding_side = "right"
    model, _ = load_model(str(model_dir))
    if not 0 <= layer < len(model.model.layers):
        raise ValueError(layer)
    captured = []

    def save_last(_module, _args, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    hook = model.model.layers[layer].register_forward_hook(save_last)
    embeddings = []
    texts = record_text + query_text
    try:
        for start in range(0, len(texts), batch_size):
            packed = tokenizer(texts[start:start + batch_size], add_special_tokens=False,
                               padding=True, return_tensors="pt").to("cuda")
            lengths = packed["attention_mask"].sum(-1)
            captured.clear()
            model.model(**packed, use_cache=False)
            hidden, = captured
            rows = torch.arange(len(lengths), device=lengths.device)
            chosen = hidden[rows, lengths-1].float()
            normalizer = chosen.square().mean(dim=1, keepdim=True).sqrt()
            embeddings.append((chosen / normalizer).cpu().numpy())
    finally:
        hook.remove()
    features = np.concatenate(embeddings)
    if not np.isfinite(features).all() or not np.allclose(np.linalg.norm(features, axis=1),
                                                         np.sqrt(features.shape[1]), atol=4e-6):
        raise ValueError("Encoder output is non-finite or has incorrect normalization")
    return features[:len(record_text)], features[len(record_text):], tokenizer, transformers_version, reuse


def _sha256(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_structured(batch):
    s = batch["rec_s"] == batch["surname"][:, None]
    p = batch["rec_p"] == batch["job"][:, None]
    type_, y = batch["kind"], batch["y"]
    public, interfere, assist = (type_ == j for j in range(3))
    expected = torch.where(public[:, None], s, torch.where(interfere[:, None], p, s & p))
    assert torch.all(expected.sum(1) == 1) and torch.equal(expected.long().argmax(1), y)
    assert torch.all(s[interfere].sum(1) == 4) and torch.all(~s[interfere].gather(1, y[interfere,None]))
    assert torch.all(s[assist].sum(1) == 4) and torch.all(p[assist].sum(1) == 4)
    assert torch.all((batch["z"] == -1) | (batch["z"] == 1))


def audit(out, tables):
    record_text, query_text, record_meta, query_meta = tables
    cache = FeatureCache(out, "natural", "cpu")
    comparison = FeatureCache(out, "orthogonal", "cpu")
    samples, audits, split_check = [], {}, {}
    for split in SPLITS:
        gen = Generator(cache, split, seed=6024)
        orth = Generator(comparison, split, seed=6024)
        split_check[split] = None
        for kind in range(3):
            b = gen.group_batch(100, kind, materialize=False)
            same = orth.group_batch(100, kind, materialize=False)
            _check_structured(b)
            assert all(torch.equal(v, same[k]) for k, v in b.items())
            for i, ids in enumerate(b["rid"].numpy()):
                j_ids = b["rec_p"][i].numpy()
                s_ids = b["rec_s"][i].numpy()
                for r, p, s in zip(ids, j_ids, s_ids):
                    assert tuple(record_meta[r][:3]) == (split, s, p)
                qid = int(b["qid"][i])
                assert tuple(query_meta[qid][:4]) == (split, kind, b["surname"][i], b["job"][i])
                assert bool(query_text[qid])
            split_check[split] = b["z"].numpy().tobytes()
            row = b["rid"][0].tolist()
            bits = ((b["z"][0].numpy()+1)/2).astype(np.int8)
            samples.append({
                "split": split, "kind": kind, "query": query_text[int(b["qid"][0])],
                "candidate_text": [record_text[i] for i in row],
                "codes": ["".join(map(str, code)) for code in bits.tolist()],
                "answer_position_0based": int(b["y"][0]),
            })
        large = gen.batch(8192, 0.05, materialize=False)
        _check_structured(large)
        audits[split] = gen.statistics()
    assert len(set(split_check.values())) == len(SPLITS)
    (out/"data_quality.json").write_text(json.dumps({
        "validated_rendered_samples_per_kind_and_split": 100,
        "extra_structurally_validated_mixed_samples_per_split": 8192,
        "same_examples_cross_representation": True,
        "independent_first_batches_across_splits": True,
        "all_title_text_checked": True,
        "audit_statistics": audits,
    }, indent=2, ensure_ascii=False)+"\n")
    (out/"example_queries.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/data/share/Qwen3-0.6B-Base"))
    parser.add_argument("--layer", type=int, default=19)
    parser.add_argument("--encode-batch", type=int, default=128)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    record_text, query_text, record_meta, query_meta, record_ids, query_ids, orth_x, orth_q = rendered_tables()
    natural_x, natural_q, tok, hf_version, reused = encode_tables(
        args.model, args.layer, record_text, query_text, args.encode_batch,
    )
    if natural_x.shape != orth_x.shape or natural_q.shape != orth_q.shape:
        raise ValueError("Encoder and orthogonal table shapes differ")
    rec_jobs, rec_lengths = _lexical_counts(tok, record_text, [x[2::2] for x in record_meta])
    q_jobs, q_lengths = _lexical_counts(tok, query_text, [x[3::2] for x in query_meta])
    tmp = out/"features.inprogress.npz"
    np.savez_compressed(tmp, natural_records=natural_x, natural_queries=natural_q,
                        orthogonal_records=orth_x, orthogonal_queries=orth_q,
                        record_ids=record_ids, query_ids=query_ids,
                        record_tokens=rec_lengths, query_tokens=q_lengths,
                        job_record_tokens=rec_jobs, job_query_tokens=q_jobs)
    tmp.replace(out/"features.npz")
    audit(out, (record_text, query_text, record_meta, query_meta))
    (out/"text_inventory.json").write_text(json.dumps({
        "records": list(zip(record_text, record_meta)), "queries": list(zip(query_text, query_meta)),
    }, ensure_ascii=False)+"\n")
    metadata_path = args.model/".cache"/"huggingface"/"download"/"config.json.metadata"
    upstream = metadata_path.read_text().splitlines()[0] if metadata_path.exists() else None
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              check=True, capture_output=True, text=True).stdout.strip()
    asset = {
        "asset_id": "model_qwen3_0p6b_base",
        "checkpoint": str(args.model),
        "checkpoint_revision_from_local_metadata": upstream,
        "files": {name: {"sha256": _sha256(args.model/name), "size": (args.model/name).stat().st_size}
                  for name in ("config.json", "tokenizer.json", "model.safetensors")},
        "torch": torch.__version__, "transformers": hf_version, "width": natural_x.shape[1],
        "model_compute_dtype": "bfloat16-native", "cache_dtype": "float32", "device": str(torch.cuda.get_device_name()),
        "layer_zero_based": args.layer, "hook": "post-decoder-block before subsequent block",
        "pooling": "last nonpadding token", "normalize": "per-row RMS=1",
        "reused_model_loader": str(reused/"native.py"), "workspace_head": git_head,
        "data_source_sha256": _sha256(Path(__file__)),
        "num_record_texts": len(record_text), "num_query_texts": len(query_text),
        "splits": SPLITS, "templates_per_kind_and_split": 4,
        "zipf_probability": dict(zip(JOB_NAMES, P_JOB.tolist())),
        "semantic_features_exclude_position_and_verification_code": True,
        "sample_order": "independent uniform permutation of all 32 slots",
        "code_sampling": "32 independent fair bits per record, no rejection",
        "lexical_counts": "Qwen tokenizer offsets intersecting the occupation phrase, separately for visible record and query text",
        "orthogonal_features": "disjoint surname/occupation/pair/intent/reference one-hot coordinates, row RMS=1",
        "features_sha256": _sha256(out/"features.npz"),
    }
    (out/"data_manifest.json").write_text(json.dumps(asset, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(asset, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
