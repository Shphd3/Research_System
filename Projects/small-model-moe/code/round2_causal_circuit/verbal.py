"""Propose non-arithmetic distant constraints from paired verbal alternatives."""
from collections import Counter
import re

from tokenizers import Tokenizer

from proof_cases import BASE, OUT, content, edit_text, save_jsonl, token_audit

CONTRASTS = (
    ('even', 'odd'), ('positive', 'negative'), ('ascending', 'descending'),
    ('nondecreasing', 'nonincreasing'), ('increasing', 'decreasing'),
    ('directed', 'undirected'), ('clockwise', 'counterclockwise'),
    ('maximum', 'minimum'), ('vertical', 'horizontal'),
    ('independent', 'dependent'), ('always', 'never'), ('integer', 'fraction'),
    ('perpendicular', 'parallel'), ('inclusive', 'exclusive'), ('at most', 'at least'),
    ('upper', 'lower'), ('evenly', 'unevenly'), ('cyclic', 'acyclic'),
    ('continuous', 'discrete'), ('open', 'closed'), ('larger', 'smaller'),
    ('first', 'last'), ('left', 'right'), ('distinct', 'identical'),
    ('strictly', 'weakly'), ('converges', 'diverges'), ('greater than', 'less than'),
    ('forwards', 'backwards'), ('one-based','zero-based'),
    ('uniform', 'nonuniform'), ('valid','invalid'), ('rational','irrational'),
    ('symmetric','asymmetric'), ('connected','disconnected'),
    ('doubles','halves'), ('simultaneously','sequentially'),
    ('nonnegative','nonpositive'), ('reflects','refracts'))
CONTEXT = re.compile(r'\b[a-z][a-z\d_-]{2,}\b',re.I)
STOP = set('the that this same is are some all any with which when and from for one can should must musts given because condition then about will which have into step constraints such thus also but something'.split())


def context(text, left, right):
    span = text[max(0,left-72):left] + ' ' + text[right:min(len(text),right+75)]
    return {x.casefold().rstrip('s') for x in CONTEXT.findall(span)} - STOP


def candidates(doc, encoders):
    p_end = len('Problem:\n' + doc['problem'])
    text = doc['text']
    for term1, term2 in CONTRASTS:
        pattern = re.compile(r'(?<![\w-])(?:'+re.escape(term1)+'|'+re.escape(term2)+r')(?![\w-])', re.I)
        sources = list(pattern.finditer(text, 0, p_end))
        if len(sources) != 1:
            continue
        src = sources[0]
        matches = list(pattern.finditer(text, p_end))
        if not matches or matches[0].group().casefold() != src.group().casefold():
            continue
        t = matches[0]
        if t.start() < doc['trace_start'] + 120:
            continue
        overlap = sorted(context(text[:p_end],*src.span()) & context(text,*t.span()))
        source_excerpt = text[max(0,src.start()-65):min(p_end,src.end()+65)]
        step = next((s for s in doc['steps'] if s['start'] <= t.start() < s['end']), None)
        if not step or not overlap:
            continue
        current = t.group()
        alternative = term2 if current.casefold() == term1 else term1
        alternative = alternative.capitalize() if current[0].isupper() else alternative
        prefix = text[:t.start()]
        src_replace = alternative.capitalize() if src.group()[0].isupper() else alternative.lower()
        edit = (*src.span(),src_replace)
        flipped = edit_text(prefix,edit)
        enc = {m: f(prefix) for m,f in encoders.items()}
        distances = {}
        idx = {}
        for m,f in encoders.items():
            indices = token_audit(f,enc[m],flipped)
            if indices:
                distances[m] = len(enc[m].ids)-indices[1]
                idx[m] = indices
        if len(distances) != 2 or min(distances.values()) < 50:
            continue
        yield dict(id=f"{doc['id']}/{step['id']}/{t.start()}",doc=doc['id'],
                   family=doc['family'],domain=doc['domain'],split=doc['split'],
                   group='candidate_unadjudicated',target=step['text'],
                   decision_span=t.span(),options=[current,alternative],gold=0,
                   orig=prefix,flip_premise=flipped,irrelevant_ctrl=prefix,
                   control_status='missing',distance_mismatch=None,
                   premise_dist=distances,premise=dict(tokens=idx,text=source_excerpt,
                                                      source_span=src.span(),edit=edit),
                   overlap=overlap,evidence='unadjudicated_verbal_alternative')


def main():
    tok = {m: Tokenizer.from_file(str(path/'tokenizer.json')) for m,path in BASE.items()}
    enc = {m: (lambda text,t=t: t.encode(text,add_special_tokens=False)) for m,t in tok.items()}
    rows = [p for row in content(OUT/'openthoughts90.jsonl') for p in candidates(row,enc)]
    save_jsonl(OUT/'openthoughts_verbal_candidates.jsonl',rows)
    print(len(rows),Counter(p['domain'] for p in rows))


if __name__=='__main__':
    main()
