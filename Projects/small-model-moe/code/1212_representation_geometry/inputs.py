"""Build aligned, observation-only test inputs. No model-dependent filtering."""
from collections import defaultdict
from pathlib import Path
import argparse, hashlib, io, json, random, re
import numpy as np
from tokenizers import Tokenizer
import zstandard as zstd

SEED = 12122026
BASE = Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official')
SHARD = Path('/mnt/bucket/109_cache_dir/hf_data/dclm_eval_holdout/global-shard_02_of_10/local-shard_0_of_10/shard_00000000_processed.jsonl.zst')
NAMES = 'Mary Sarah Anna Jane Amy Kate Susan Lisa Rose Laura Grace Rachel Emily Maria'.split()
COLORS = 'red blue green yellow pink orange purple brown white black gray silver gold'.split()
FUNCTIONS = dict(camera='take photos', jacket='stay warm', pen='write on paper', spoon='eat soup',
                 phone='make calls', key='unlock a door', guitar='play music', towel='dry her hands',
                 calculator='do arithmetic', mirror='see her reflection', umbrella='stay dry in the rain',
                 lamp='light a room', scissors='cut paper', wallet='carry money', bottle='carry water',
                 ruler='measure length')
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')

def panel(text, tok, rng):
    # Offsets align to the original UTF-8 text, not to decoded subword strings.
    text = text[:6000]
    if len(text)<640 or '\n' not in text or sum(c.isascii() and c.isalpha() for c in text[:1000])<550:
        return
    enc = tok.encode(text, add_special_tokens=False)
    if len(enc.ids)<256:
        return
    offsets, ids = enc.offsets[:256], enc.ids[:256]
    end = offsets[-1][1]
    prefix = text[:end]
    if sum(len(line.strip())>=80 for line in prefix.splitlines())<2:
        return
    cuts = np.array([m.end() for m in re.finditer(r'[.!?][”"\)\]]*\s+(?=[A-Z])|\n+',prefix)])
    breaks = np.array([m.end() for m in re.finditer(r'\n+',prefix)])
    # Whole alphabetic tokens only. The two endpoints never have identical casefolded text.
    words = {}
    for i,(a,b) in enumerate(offsets):
        word=text[a:b].strip()
        if i<8 or not re.fullmatch(r'[a-zA-Z]+',word):
            continue
        a = b-len(word)
        if (a and text[a-1].isalnum()) or (b<len(text) and text[b].isalnum()):
            continue
        words[i]=(word.lower(),int(cuts.searchsorted(a,side='right')),int(breaks.searchsorted(a,side='right')))
    bins=[[i for i in words if lo<=i<lo+31] for lo in range(8,256,31)]
    if any(not b for b in bins):
        return
    groups=defaultdict(lambda:[[],[],[]])
    for i,(x,si,pi) in words.items():
        for j in range(i+4,min(256,i+29)):
            if j not in words:
                continue
            y,sj,pj=words[j]
            if x==y:
                continue
            kind=2 if pi!=pj else (1 if si!=sj else 0)
            groups[i//64,j-i][kind].append([i,j])
    triples=[[rng.choice(a) for a in lst] for lst in groups.values() if all(lst)]
    if len(triples)<8:
        return
    triples=rng.sample(triples,min(24,len(triples)))
    return dict(ids=ids,prefix_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                cka=[rng.choice(b) for b in bins],triples=triples)

def natural(tok,n):
    rng=random.Random(SEED)
    docs=[]; seen=set()
    with SHARD.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as raw,io.TextIOWrapper(raw,encoding='utf-8') as lines:
        for line_num,line in enumerate(lines,1):
            row=json.loads(line)
            site=hashlib.sha256((row.get('url') or str(line_num)).encode()).hexdigest()
            if site in seen:
                continue
            doc=panel(row['text'],tok,rng)
            if not doc or doc['prefix_sha256'] in seen:
                continue
            seen.update((site,doc['prefix_sha256']))
            docs.append(dict(line=line_num,**doc))
            if len(docs)==n:
                return docs
    raise ValueError(f'only {len(docs)} of {n} eligible')

def stories(tok,n):
    rng=random.Random(SEED+1); result=[]
    for fid in range(-1,n):
        names,items,colors=(['Alice','Emma'],['camera','jacket'],COLORS[:4]) if fid==-1 else (
            rng.sample(NAMES,2),rng.sample(list(FUNCTIONS),2),rng.sample(COLORS,4))
        # 2x2: swap either, both or neither of the two object-color bindings across people.
        cids=[tok.encode(' '+c,add_special_tokens=False).ids for c in colors]
        assert all(len(c)==1 for c in cids)
        cids=[c[0] for c in cids]
        for style in ['name','use']:
            for query in range(4):
                owner,item=divmod(query,2)
                obj=f"{names[owner]}'s {items[item]}" if style=='name' else (
                    f'the item {names[owner]} uses to {FUNCTIONS[items[item]]}')
                variants=[]
                for flip in [0,1,2,3]:
                    order=[r^(2 if (flip>>(r%2))&1 else 0) for r in range(4)]
                    sentences=[f'{names[r//2]} put her {items[r%2]} in the {colors[order[r]]} locker.' for r in range(4)]
                    prefix=' '.join(sentences[:2])+'\n\n'+' '.join(sentences[2:])+'\n\n'
                    text=prefix+f'Question: Where is {obj}?\nAnswer: It is in the'
                    enc=tok.encode(text,add_special_tokens=False)
                    p=[i for i,a in enumerate(enc.ids) if a in cids]
                    assert len(p)==4 and [enc.ids[i] for i in p]==[cids[i] for i in order]
                    variants.append(dict(family=fid,style=style,query=query,flip=flip,names=names,items=items,
                        colors=colors,cids=cids,text=text,ids=enc.ids,answer=order[query],positions=p,
                        question=enc.ids.index(tok.encode('Question',add_special_tokens=False).ids[0])))
                for v in variants:
                    changed=[i for i,(x,y) in enumerate(zip(variants[0]['ids'],v['ids'])) if x!=y]
                    assert changed==[p[r] for r in range(4) if (v['flip']>>(r%2))&1]
                    assert len(v['ids'])==len(variants[0]['ids']) and v['ids'][-1]==variants[0]['ids'][-1]
                result.extend(variants)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);out=ap.parse_args().out
    out.mkdir(exist_ok=False)
    tok=Tokenizer.from_file(str(BASE/'tokenizer.json'))
    fixed=stories(tok,128)
    docs=natural(tok,384)
    for name,rows in [('stories',fixed),('natural',docs)]:
        (out/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    meta=dict(seed=SEED,source=str(SHARD),source_sha256=sha(SHARD),model=str(BASE),
              sha256={p.name:sha(p) for p in [BASE/'model.safetensors',BASE/'tokenizer.json',BASE/'config.json',
                                          out/'stories.jsonl',out/'natural.jsonl',Path(__file__)]},
              n_docs=len(docs),matched_triples=sum(len(d['triples']) for d in docs),last_source_line=docs[-1]['line'],
              n_families=128,n_fixed=1,n_prompts=len(fixed),zstandard=zstd.__version__)
    assert meta['sha256']['model.safetensors']=='cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba'
    assert meta['sha256']['tokenizer.json']=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    dump(out/'manifest.json',meta);print(meta)
