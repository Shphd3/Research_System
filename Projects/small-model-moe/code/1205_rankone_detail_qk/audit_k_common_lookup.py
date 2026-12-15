"""Exploratory two-choice lookup once the natural panel showed a behavior floor."""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from audit_k_common import LockedAttention, load_checkpoint, retrieval


def lookup_panel(tokenizer_path):
    tokenize = Tokenizer.from_file(str(tokenizer_path))
    def encode(text):
        return tokenize.encode(text, add_special_tokens=False).ids

    demos = (
        "orange -> David\nviolet -> Susan\norange -> David\nviolet -> Susan\n\n",
        "Locker | Owner\norange | David\nviolet | Susan\nOwner of orange: David\n\nLocker | Owner\n",
    )
    result = []
    for family, demo in enumerate(demos):
        for colors in [("red","blue"),("green","yellow"),("black","white"),("pink","brown")]:
            for names in [(" Alice"," Bob"),(" John"," Mary")]:
                for target in colors:
                    a, b = names
                    gold_id, wrong_id = [encode(name)[0] for name in names]
                    sep = " ->" if family == 0 else " |"
                    end = f"{target} ->" if family == 0 else f"Owner of {target}:"
                    prefixes = [demo+f"{first}{sep}{a}\n{second}{sep}{b}\n"+end
                                for first, second in (colors, colors[::-1])]
                    x, y = [encode(line) for line in prefixes]
                    assert x[-1] == y[-1] and sorted(x) == sorted(y)
                    changed = [i for i,(u,v) in enumerate(zip(x,y)) if u != v]
                    first_role, second_role = changed
                    name_pos = [x.index(gold_id), x.index(wrong_id)]
                    assert first_role <= name_pos[0] < second_role <= name_pos[1]
                    spans = {key:list(range(role, n+1)) for key, role, n in
                             zip((gold_id,wrong_id), changed, name_pos)}
                    pair = f"{family}_{colors[0]}_{target}_{a.strip()}"
                    choices = [(gold_id,wrong_id,a,b),(wrong_id,gold_id,b,a)]
                    if target != colors[0]:
                        choices.reverse()
                    for side, prefix, ids, (gold,wrong,expected,alternative) in zip(
                            "AB",prefixes,(x,y),choices):
                        assert len(encode(expected)) == len(encode(alternative)) == 1
                        result.append(dict(pair=pair,family=f"lookup_{family}",side=side, ids=ids,
                                           prefix=prefix,expected=expected,alternative=alternative,
                                           gold=gold,wrong=wrong,spans=spans))
    return result


def repeat_panel(tokenizer_path, tokens_path):
    """Unique preceding same-context gold and foil in a fixed 512-token block."""
    import numpy as np

    tokenize = Tokenizer.from_file(str(tokenizer_path))
    tokens = np.load(tokens_path, mmap_mode="r")[:-1].reshape(1024,2048)
    result=[]
    for seq in np.random.default_rng(17).permutation(len(tokens)):
        chosen = None
        for window, block in enumerate(tokens[seq].reshape(4,512)):
            seen = {}
            for end in range(4,len(block)):
                key = tuple(block[end-4:end])
                past = seen.setdefault(key, [])
                if len(past)==2 and min(end-past[0],end-past[1]) >= 8:
                    a,b=past
                    if abs(a-b)<=32 and block[a]!=block[b] and block[end] in (block[a],block[b]):
                        matches = [i for i in past if block[i]==block[end]]
                        gold_pos = matches[0]
                        foil_pos = b if gold_pos == a else a
                        ids = block[:end].tolist()
                        gold,wrong=int(block[gold_pos]),int(block[foil_pos])
                        chosen=dict(pair=f"seq{seq:04}_{window}_{end}",family="dclm_repeat",
                            side="A",ids=ids,prefix=tokenize.decode(ids),expected=tokenize.decode([gold]),
                            alternative=tokenize.decode([wrong]),gold=gold,wrong=wrong,
                            gold_pos=gold_pos,wrong_pos=foil_pos,
                            spans={gold:list(range(gold_pos-4,gold_pos+1)),
                                   wrong:list(range(foil_pos-4,foil_pos+1))})
                        break
                past.append(end)
            if chosen:
                result.append(chosen)
                break
        if len(result)==96:
            break
    if len(result)<32:
        raise ValueError(f"Insufficient literal repeats: {len(result)}")
    return result


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    panel=repeat_panel(args.tokenizer,args.repeat_tokens) if args.repeat_tokens else lookup_panel(args.tokenizer)
    model,_,_,_=load_checkpoint(args.config,args.checkpoint,args.out.parent)
    args.out.mkdir(exist_ok=True)
    audit=LockedAttention(model)
    def native_forward(inputs):
        for i,site in audit.sites:
            site.forward=audit.original[i]
        try:
            return model.forward_features(inputs)
        finally:
            audit.install()
    retrieval(model,audit,panel,args.out,native_forward)
    assert audit.energy_error < 5e-5
    print(f"Lookup complete: {len(panel)} prompts.",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","checkpoint","out","tokenizer"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--repeat-tokens",type=Path)
    run(p.parse_args())
