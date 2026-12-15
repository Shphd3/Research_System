"""Audit archived table, key edit and distractor offsets without changing any panel."""
from pathlib import Path
import json
import numpy as np
from a_data import Dataset, OUT, ROOT, DIGITS
from train_split import dump,digest


def execute():
    occupied=set();counts={};manifest={}
    for split in ("train","val","test"):
        n=0
        with (ROOT/(split+".jsonl")).open() as f:
            for line in f:
                r=json.loads(line);fp=r["fingerprints"];n+=1
                if len(set(fp))!=3 or occupied.intersection(fp):raise ValueError("Base/edit split overlap")
                occupied.update(fp)
        counts[split]=n;manifest[split]=digest(ROOT/(split+".jsonl"))
    records=[]
    for split in ("val","test"):
        original=Dataset(split)
        for distance in (0,128,256):
            for variant in ("","flip","ctrl"):
                full=Dataset(split,variant,distance)
                short=Dataset(split,variant)
                if not np.array_equal(full.d["lengths"]-short.d["lengths"],np.full(len(full),distance)):raise ValueError
                if not np.array_equal(full.d["distance"]-short.d["distance"],np.full(len(full),distance)):raise ValueError
                if np.any(full.d["labels"]!=original.d["labels"])!=(variant=="flip"):raise ValueError
                if variant=="flip" and not np.all(full.d["labels"]!=original.d["labels"]):raise ValueError
                rr=np.arange(len(full))
                for hop,field in [(0,"middle"),(1,"end")]:
                    slots=full.d["evidence_pos"][:,hop]
                    if not np.array_equal(full.d["input_ids"][rr,slots],DIGITS[full.d[field]]):raise ValueError
                records.append(dict(split=split,added_tokens=distance,version=variant or "orig",n=len(full),
                             min_len=int(full.d["lengths"].min()),max_len=int(full.d["lengths"].max())))
    dump(OUT/"panel_audit.json",dict(splits=counts,source_sha256=manifest,
               distinct_base_and_edit_fingerprints=len(occupied),retokenization="frozen 1201 panel; 256 appends same distractor records in reverse row order",
               key_evidence_tokens_and_labels_validated=True,verified=records))


if __name__=="__main__":execute()
