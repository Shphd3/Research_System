"""Build the Round 1 ProofWriter OWA panel from its pinned gold graph export."""

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re

import pyarrow.parquet as parquet


REVISION = "9be2d7bac9fe776c2b9155259a907838e90cf559"
LFS_SHA256 = "03305265ef072de219cb10718366d652734bcd0e5ca615c22d3f6d726246475c"
SOURCE_URL = f"https://huggingface.co/datasets/rlhf-and-friends/proofwriter/resolve/{REVISION}/OWA/test.parquet"
DEPTHS = (2, 3, 5)
COUNTS = {"discovery": 30, "holdout": 20}
VARIABLES = {"someone", "something"}
ATOM_KEYS = ("subject", "relation", "object", "polarity")
SEED = "1130-long-range-proofwriter-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stable_key(*parts):
    return digest(json.dumps([SEED, *parts], ensure_ascii=False).encode())


def atom(record):
    return tuple(record[key] for key in ATOM_KEYS)


def parse(expression):
    """Parse the published parenthesized apply/derivation tree."""
    tokens = iter(re.findall(r"\(|\)|->|%|[A-Za-z]+\d+|\S", expression))
    node = []
    stack = [node]
    for token in tokens:
        if token == "(":
            child = []
            stack[-1].append(child)
            stack.append(child)
        elif token == ")":
            if len(stack) == 1:
                raise ValueError("unbalanced_tree")
            stack.pop()
        else:
            stack[-1].append(token)
    if len(stack) != 1 or len(node) != 1:
        raise ValueError("unbalanced_tree")
    return node[0]


def proof_applications(tree):
    """Return unique applications in topological order and the root ID."""
    applications = {}

    def visit(node):
        if isinstance(node, str):
            if not re.fullmatch(r"triple\d+", node):
                raise ValueError("invalid_leaf")
            return [node]
        if len(node) == 3 and node[1] == "->":
            premises = tuple(visit(node[0]))
            target = node[2]
            if len(target) != 3 or target[1] != "%":
                raise ValueError("invalid_application")
            rule_id, _, result_id = target
            if not premises or not re.fullmatch(r"rule\d+", rule_id) or not re.fullmatch(r"int\d+", result_id):
                raise ValueError("invalid_application")
            use = (rule_id, premises)
            if result_id in applications and applications[result_id] != use:
                raise ValueError("conflicting_intermediate_definition")
            applications.setdefault(result_id, use)
            return [result_id]
        return list(itertools.chain.from_iterable(visit(child) for child in node))

    roots = visit(parse(tree))
    if len(roots) != 1 or roots[0] not in applications:
        raise ValueError("invalid_proof_root")
    return applications, roots[0]


def entities(literals):
    names = {a[0] for a in literals}
    names.update(a[2] for a in literals if a[1] != "is")
    return sorted(names - VARIABLES)


def grounding(literal, entity):
    subject, relation, target, polarity = literal
    return (entity if subject in VARIABLES else subject, relation,
            entity if target in VARIABLES else target, polarity)


def ground_rules(rules, names):
    grounded = {}
    for rule_id, rule in rules.items():
        premises = [atom(premise) for premise in rule["premises"]]
        conclusion = atom(rule["conclusion"])
        has_variable = any(a[0] in VARIABLES or a[2] in VARIABLES for a in [*premises, conclusion])
        grounded[rule_id] = [
            (tuple(grounding(p, name) for p in premises), grounding(conclusion, name))
            for name in names if has_variable
        ] if has_variable else [(tuple(premises), conclusion)]
    return grounded


def deductive_closure(fact_atoms, grounded):
    known = set(fact_atoms)
    all_groundings = list(itertools.chain.from_iterable(grounded.values()))
    while True:
        inferred = {result for antecedents, result in all_groundings if all(premise in known for premise in antecedents)}
        if inferred <= known:
            return known
        known.update(inferred)


def proof_structure(applications, root_id, fact_atoms, intermediates, rules, grounded):
    """Check each gold edge against the released rule and exact ground atoms."""
    known = dict(fact_atoms)
    depths = dict.fromkeys(fact_atoms, 0)
    templates = dict.fromkeys(fact_atoms, "F")
    operations = {}
    for result_id, (rule_id, premises) in applications.items():
        target = atom(intermediates[result_id])
        children = Counter(known[premise] for premise in premises)
        if not any(target == result and children == Counter(antecedents)
                   for antecedents, result in grounded[rule_id]):
            raise ValueError("gold_application_grounding_mismatch")
        known[result_id] = target
        depths[result_id] = 1 + max(depths[premise] for premise in premises)
        signature = "A" if target[1] == "is" else "R"
        body = rules[rule_id]["premises"]
        scope = "V" if any(p["subject"] in VARIABLES or p["object"] in VARIABLES for p in body) else "C"
        # Anonymize all lexical slots and sort unordered rule antecedents.
        children_signature = ",".join(sorted(templates[premise] for premise in premises))
        templates[result_id] = f"{signature}{scope}({children_signature})"
        operation = "single_premise" if len(premises) == 1 else "conjunction"
        operations[result_id] = f"infer_{operation}_{'attribute' if signature == 'A' else 'relation'}"
    return depths[root_id], templates[root_id], operations


def context_spans(row):
    header = "Facts and rules:\n"
    context = row["theory_text"]
    spans = []
    cursor = 0
    for record in itertools.chain(row["facts"], row["rules"]):
        line = record["text"]
        left = context.find(line, cursor)
        if left < 0 or context[cursor:left].strip():
            raise ValueError("source_text_span_mismatch")
        cursor = left + len(line)
        is_fact = record["id"].startswith("triple")
        if is_fact:
            operation = "fact_attribute" if record["relation"] == "is" else "fact_relation"
        else:
            operation = "rule_single_premise" if len(record["premises"]) == 1 else "rule_conjunction"
        spans.append({"start": len(header) + left, "end": len(header) + cursor, "text": line,
                      "operation": operation, "role": "fact" if is_fact else "rule", "source_id": record["id"]})
    if context[cursor:].strip():
        raise ValueError("unmapped_source_text")
    return header + context + "\n\nDerived facts:\n", spans


def foil_for(target, sentence, universe, closure, key):
    subject, relation, obj, polarity = target
    suffix = f" {obj}."
    if not sentence.endswith(suffix):
        raise ValueError("gold_sentence_unrecognized_suffix")
    candidates = {literal[2] for literal in universe if literal[1] == relation}
    candidates = [other for other in candidates if (subject, relation, other, polarity) not in closure]
    if not candidates:
        raise ValueError("no_matched_nonentailed_foil")
    matched = min(candidates, key=lambda other: (abs(len(obj.split()) - len(other.split())),
                                                  stable_key("foil", key, other)))
    return sentence[:-len(suffix)] + f" {matched}."


def render(row, question, graph, index):
    applications, root_id = proof_applications(graph["tree"])
    intermediates = {record["id"]: record for record in graph["intermediates"]}
    if set(intermediates) != applications.keys() or atom(intermediates[root_id]) != atom(question["query"]):
        raise ValueError("gold_root_or_intermediates_mismatch")
    depth = question["qdep"]
    literal_facts = {record["id"]: atom(record) for record in row["facts"]}
    rules = {record["id"]: record for record in row["rules"]}
    universe = set(literal_facts.values()) | {
        atom(item) for rule in rules.values() for item in [*rule["premises"], rule["conclusion"]]
    } | {atom(item) for item in intermediates.values()}
    if any(literal[-1] not in {"+", "-"} for literal in universe):
        raise ValueError("ambiguous_non_explicit_polarity")
    grounded = ground_rules(rules, entities(universe))
    actual_depth, template, operations = proof_structure(applications, root_id, literal_facts, intermediates, rules, grounded)
    if depth != actual_depth:
        raise ValueError("gold_depth_mismatch")
    closure = deductive_closure(literal_facts.values(), grounded)
    text, steps = context_spans(row)
    identifier = f"{row['id']}/{question['id']}"
    probes = []
    for source_id in applications:
        result = intermediates[source_id]
        sentence = result["text"]
        if not sentence:
            raise ValueError("gold_sentence_empty")
        if atom(result) not in closure:
            raise ValueError("gold_not_in_theory_closure")
        foil = foil_for(atom(result), sentence, universe, closure, f"{identifier}/{source_id}")
        gold_first = int(stable_key("option-order", identifier, source_id), 16) % 2 == 0
        options = [sentence, foil] if gold_first else [foil, sentence]
        step_id = len(steps)
        probes.append({"step_id": step_id, "prompt": text, "options": options, "gold": int(not gold_first),
                       "foil_kind": "same_subject_relation_polarity_unentailed_object"})
        start = len(text)
        text += sentence + "\n"
        steps.append({"start": start, "end": start + len(sentence), "text": sentence,
                      "operation": operations[source_id], "role": "inference", "source_id": source_id})
    numbered = {record["source_id"]: i for i, record in enumerate(steps)}
    for step_id, step in enumerate(steps):
        step["id"] = step_id
    edges = []
    for result_id, (rule_id, premises) in applications.items():
        edges.append({"source": numbered[rule_id], "target": numbered[result_id], "kind": "gold_rule"})
        for premise_id in dict.fromkeys(premises):
            edges.append({"source": numbered[premise_id], "target": numbered[result_id], "kind": "gold_premise"})
    return {"id": identifier, "dataset": "proofwriter", "domain": "attribute" if row["family"].startswith("Att") else "relation",
            "family": f"PW-{digest(template.encode())[:12]}", "depth": depth, "text": text, "steps": steps,
            "edges": edges, "probes": probes, "gold_root_step": numbered[root_id],
            "source": {"theory_id": row["id"], "theory_family": row["family"], "theory_depth": row["depth"],
                       "question_id": question["id"], "question": question["text"], "answer": question["answer"],
                       "template": template, "proof_graph_index": index, "proof_graph": graph,
                       "theory_text": row["theory_text"], "published_subset": "OWA", "published_split": "test"}}


def candidates(path):
    eligible = []
    rejected = Counter()
    source_count = Counter()
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            depth = row["depth"]
            if depth not in DEPTHS:
                continue
            source_count[depth] += 1
            questions = sorted(row["questions"], key=lambda q: stable_key("question", row["id"], q["id"]))
            result = None
            for q in questions:
                if q["answer"] != "True" or q["qdep"] != depth:
                    continue
                for graph_id, graph in enumerate(q["proof_graph"]):
                    try:
                        result = render(row, q, graph, graph_id)
                    except ValueError as exc:
                        rejected[str(exc)] += 1
                        continue
                    break
                if result is not None:
                    break
            if result is not None:
                eligible.append(result)
    return eligible, source_count, rejected


def sample(eligible):
    grouped = defaultdict(lambda: defaultdict(list))
    for result in eligible:
        family = result["family"]
        split = "holdout" if int(stable_key("split", family), 16) % 10 < 4 else "discovery"
        result["split"] = split
        grouped[(result["depth"], split)][family].append(result)
    output = []
    for depth in DEPTHS:
        for split, amount in COUNTS.items():
            by_family = grouped[(depth, split)]
            families = sorted(by_family, key=lambda name: stable_key("family-order", name))
            by_family = [sorted(by_family[name], key=lambda row: stable_key("sample", row["id"])) for name in families]
            chosen = [row for group in itertools.zip_longest(*by_family) for row in group if row is not None][:amount]
            if len(chosen) < amount or len({row['family'] for row in chosen}) < 3:
                raise ValueError(f"Insufficient independent template support for {depth=} {split=}")
            output.extend(chosen)
    return output


def validate(rows):
    assert len(rows) == 150
    assert len({row["source"]["theory_id"] for row in rows}) == len(rows)
    discovery = {row["family"] for row in rows if row["split"] == "discovery"}
    holdout = {row["family"] for row in rows if row["split"] == "holdout"}
    assert not (discovery & holdout)
    for row in rows:
        text, steps = row["text"], row["steps"]
        assert all(text[s["start"]:s["end"]] == s["text"] for s in steps)
        assert all(e["source"] < e["target"] for e in row["edges"])
        for probe in row["probes"]:
            step = steps[probe["step_id"]]
            assert probe["prompt"] == text[:step["start"]]
            assert probe["options"][probe["gold"]] == step["text"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output_dir", type=Path)
    args = ap.parse_args()
    source_sha = digest(args.source.read_bytes())
    if source_sha != LFS_SHA256:
        ap.error(f"Unexpected source SHA-256 {source_sha}")
    eligible, source_counts, rejected = candidates(args.source)
    rows = sample(eligible)
    validate(rows)
    target = args.output_dir / "panel.jsonl"
    manifest = args.output_dir / "manifest.json"
    if target.exists() or manifest.exists():
        ap.error(f"Output already exists in {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    target.write_text(jsonl, encoding="utf-8")
    summary = [{"depth": depth, "split": split, "examples": len(group),
                "families": len({row["family"] for row in group}),
                "steps": sum(len(row["steps"]) for row in group),
                "probes": sum(len(row["probes"]) for row in group),
                "edges": sum(len(row["edges"]) for row in group),
                "domains": Counter(row["domain"] for row in group),
                "source_families": Counter(row["source"]["theory_family"] for row in group)}
               for depth in DEPTHS for split in COUNTS
               for group in [[row for row in rows if row["depth"] == depth and row["split"] == split]]]
    metadata = {"source": str(args.source.resolve()), "source_url": SOURCE_URL, "source_sha256": source_sha,
                "source_bytes": args.source.stat().st_size, "source_subset": "OWA", "source_split": "test",
                "revision": REVISION, "panel_sha256": digest(jsonl.encode()), "seed": SEED,
                "source_theory_counts": dict(source_counts),
                "eligible_theories_by_depth": Counter(row["depth"] for row in eligible),
                "rejected_proof_attempts": dict(rejected),
                "grouping": "Anonymized full proof topology with AND children unordered and applications tagged by result arity and rule subject scope. Family hash assigns all instances of each template to one split.",
                "behavior": "Binary likelihood ranking of a gold derived sentence and a same-subject/relation/polarity foil absent from full explicit deductive closure. Root conclusion does not use original question polarity or text in input.",
                "summary": summary}
    manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
