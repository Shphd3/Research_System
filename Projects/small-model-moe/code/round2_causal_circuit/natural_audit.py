"""Trace-local decisions with a checkable mathematical or program specification."""
from tokenizers import Tokenizer

from proof_cases import BASE, OUT, content, save_jsonl


# Each decision replaces an exact source continuation with a same-role alternative.
# Closely available derivations are recorded explicitly for the distance gate.
AUDIT = [
    ('00117', 14, 'non-positive', 'non-negative', 'a + b = 0', 'If b=-a and a is real, ab=-a²≤0.', 'algebraic_sign'),
    ('00117', 22, 'no constraint', 'a constraint', '0 = (a + b)(3ab + 1)',
     'In the a+b=0 branch, any real a and b=-a satisfy the original equation.', 'algebraic_branch'),
    ('00105', 1, '<=', '>=', 'after applying', 'YES iff total water use does not exceed C.', 'budget'),
    ('00105', 4, "can't", 'can', '1 ≤ H, x, y', 'The input lower bound excludes y=0.', 'positive_input'),
    ('01397', 3, 'inclusive', 'exclusive', 'x(1≤ x ≤ N)', 'Both endpoints are legal positions.', 'legal_endpoint'),
    ('01133', 6, 'maximum', 'minimum', 'return floor(√x)', 'The floor is the largest feasible midpoint.', 'boundary_search'),
    ('01133', 7, 'up', 'down', 'return floor(√x)', 'For mid²<x the maximum feasible midpoint is at or above mid.', 'search_update'),
    ('02030', 7, '>=', '<=', 'hot water', 'Heating by delta requires at least delta litres of hot water.', 'heating_bound'),
    ('02030', 8, '>=', '<=', 'cold water', 'Cooling by -delta requires at least -delta litres of cold water.', 'cooling_bound'),
    ('04355', 2, '>=', '<=', 'on the segment', 'The first valid multiple cannot be below a.', 'inclusive_lower_bound'),
    ('04355', 4, 'a-1', 'a+1', 'on the segment', 'Subtract cumulative count through a-1 to keep a.', 'interval_count'),
    ('03081', 5, 'ceil', 'floor', 'at least *y* percent', 'A threshold on an integer number of people must be rounded up.', 'integer_quota'),
    ('03934', 5, 'n +k', 'n -k', 'greater than *n*', 'If k divides n, strict next greater multiple is n+k.', 'strict_next_multiple'),
    ('03934', 4, 'greater', 'smaller', 'greater than *n*', 'Strict lower bound excludes values ≤n.', 'strict_next_multiple'),
    ('04158', 3, 'same', 'opposite', 'remaining bags was even', 'S-a is even iff S and a have identical parity.', 'parity'),
    ('01994', 28, '100', '500', 'discount is 100 rupees', 'The interval (1000,5000] has discount 100.', 'tier_consequence'),
    ('06155', 11, 'impossible', 'possible', 'perfectly elastic collision',
     'If v1 is nonzero, common final velocity reduces kinetic energy to one third.', 'elasticity_constraint'),
    ('08621', 12, 'possible', 'impossible', '475', 'The parity of 99 and 95 agrees, so 97 up steps and 2 down steps exist.', 'walk_feasibility'),
    ('07286', 17, 'odd', 'even', 'odd divisor', 'The polynomial x^m+1 is divisible by x+1 iff m is odd.', 'sum_of_powers'),
]


def main():
    docs = {r['id'][-5:]:r for r in content(OUT/'openthoughts90.jsonl')}
    encoders = {m:Tokenizer.from_file(str(p/'tokenizer.json')) for m,p in BASE.items()}
    out = []
    skipped = []
    for ident, step_id, word, alternative, prior, proof, rule in AUDIT:
        doc = docs[ident]
        step = doc['steps'][step_id]
        text = doc['text']
        offset = step['text'].rfind(word) if rule=='tier_consequence' else step['text'].find(word)
        prior_at = text.find(prior, 0, step['start'])
        if offset < 0 or prior_at < 0:
            skipped.append((ident,step_id,word,prior))
            continue
        i = step['start']+offset
        prefix = text[:i]
        distances = {}
        same_lengths = {}
        token_lengths = {}
        for model, t in encoders.items():
            a = t.encode(prefix+word,add_special_tokens=False)
            b = t.encode(prefix+alternative,add_special_tokens=False)
            prev = [k for k,(l,r) in enumerate(a.offsets) if l<prior_at+len(prior) and r>prior_at and r>l]
            target = [k for k,(l,r) in enumerate(a.offsets) if r>i and r>l]
            target_b = [k for k,(l,r) in enumerate(b.offsets) if r>i and r>l]
            distances[model] = min(target)-max(prev) if target and prev else 0
            same_lengths[model] = len(target)==len(target_b)
            token_lengths[model] = (len(target),len(target_b))
        if min(distances.values())<50 or not all(same_lengths.values()):
            skipped.append((ident,step_id,word,distances,token_lengths))
            continue
        out.append(dict(id=f"{doc['id']}/{step_id}/{i}/verified", doc=doc['id'],step=step_id,
                        domain=doc['domain'],split=doc['split'],family=doc['family'],group='trace_decision_audit',
                        target=step['text'],decision_span=[i,i+len(word)], options=[word,alternative],gold=0,
                        orig=prefix,flip_premise=prefix,irrelevant_ctrl=prefix,
                        control_status='missing',premise_dist=distances,
                        premise={'text':text[max(0,prior_at-35):prior_at+len(prior)+45],
                                 'source_span':[prior_at,prior_at+len(prior)]},
                        evidence=proof,rule=rule,nearest_independent_support='unresolved'))
    save_jsonl(OUT/'openthoughts_audited_candidates.jsonl',out)
    print('audited',len(out),'skipped',skipped,flush=True)

if __name__=='__main__':
    main()
