"""Summarize paired spectral controls and apply the registered branch conditions."""
import json

import numpy as np

from proof_cases import BASE, OUT, content, save_csv
from measure import load, delta, metric, signed_head


def main():
    import csv
    ci = list(csv.DictReader((OUT/'core_metrics.csv').open()))
    role_data = OUT/'spectral_role_bootstrap.csv'
    roles = list(csv.DictReader(role_data.open())) if role_data.exists() else []
    stats, raw = [], []
    decision = {}
    valid = {r['id'] for r in content(OUT/'proofwriter_verified.jsonl')}
    for m in BASE:
        spectra = load(OUT/f'spectral_verified_{m}.jsonl')
        expected = [r for r in load(OUT/f'proofwriter_{m}_scan.jsonl') if r['heads'] and r['id'] in valid]
        gate1 = [r for r in ci if r['model']==m and r['metric']=='Type II']
        concentration = [r for r in ci if r['model']==m and r['metric']=='top8_minus_random_share' and r['group']=='all']
        comparisons = {}
        for row in spectra:
            total = delta(row,'flip_premise')-delta(row,'orig')
            pairs = {}
            for h in row['spectra']:
                recovery = signed_head(row,h)/total if abs(total)>=.25 else None
                raw.append(dict(model=m,id=row['id'],family=row['family'],total_flip=total,
                                recovery=recovery,**h))
                if h['cut'] and recovery is not None:
                    k = tuple(h[n] for n in ('operator','cut','spec','layer','head'))
                    pairs.setdefault(k,{})[h['direction_type']] = recovery
            grouped = {}
            for (op,cut,spec,l,h), vals in pairs.items():
                if 'spectrum' in vals and 'random' in vals:
                    grouped.setdefault((op,cut,spec),[]).append((vals['spectrum'],vals['random']))
            for k, values in grouped.items():
                comparisons.setdefault(k,[]).append((row['family'], *np.mean(values,axis=0)))
        for (op,cut,spec), data in comparisons.items():
            fam, select, random = zip(*data)
            for key,values in [('spectral_recovery',select),('random_recovery',random),
                               ('spectral_minus_random',np.array(select)-np.array(random))]:
                metric(stats,key,values,list(fam),model=m,operator=op,cut=cut,spec=spec)
        matched = [r for r in stats if r['model']==m and r['metric']=='spectral_minus_random']
        complete = len(expected)==len(valid) and len(spectra)==len(valid) and len(matched)==12
        top = bool(concentration and concentration[0]['ci_low'] and float(concentration[0]['ci_low'])>0)
        positives = [r for r in matched if r['ci_low'] is not None and r['ci_low']>0]
        all_null = bool(matched) and all(r['ci_low'] is not None and r['ci_low']<=0<=r['ci_high'] for r in matched)
        majority_ii = bool(gate1 and float(gate1[0]['mean'])>.5)
        exact_roles = {(r['operator'],int(r['cut'])):r for r in roles if r['model']==m and
                       r['scope']=='local48' and int(r['families'])>=4 and r['ci_low']}
        options = []
        for r in positives:
            ref = exact_roles.get((r['operator'],r['cut']))
            if ref and ((r['spec']=='top' and float(ref['ci_high'])<0) or
                        (r['spec']=='rest' and float(ref['ci_low'])>0)):
                options.append(dict(operator=r['operator'],cut=r['cut'],spec=r['spec'],
                                    role_families=int(ref['families']),lower_recovery=r['ci_low']))
        pick = max(options,key=lambda x:x['lower_recovery']) if options else None
        ready = complete and len(load(OUT/f'roles_{m}.jsonl'))==len(valid)
        branch = ('2A' if ready and pick else '2B' if ready and top and all_null
                  else '2C' if ready and not top and majority_ii else None)
        decision[m] = dict(branch=branch,complete=complete,head_sites=len(expected),spectral_sites=len(spectra),
                           localized=top,spectral_positive_count=len(positives),all_intervals_cross_zero=all_null,
                           type_ii_majority=majority_ii,
                           exact_premise_control_count=0,
                           exact_role_comparisons=len(exact_roles),
                           spectral_direction=pick,
                           roles_complete=ready)
    save_csv(OUT/'spectral_patches.csv',raw)
    save_csv(OUT/'spectral_bootstrap.csv',stats)
    (OUT/'gate2_decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(decision,flush=True)

if __name__=='__main__':
    main()
