"""Compare independent item counts against final track-level aggregates."""
import csv
from pathlib import Path

from data_panel import ROOT


def reconcile(results, out):
    def rows(path):
        with path.open() as f:
            return list(csv.DictReader(f))
    if not (out/'family_vs_values_paired.csv').is_file():
        return []
    independent = rows(out/'family_vs_values_paired.csv')
    qfile, mfile = results/'qwen'/'paired_differences.csv', results/'micro'/'analysis'/'paired_arms.csv'
    q, m = {}, {}
    if qfile.exists():
        q={(r['arm'],r['control'],r['scope'],r['distance'],r['score'],r['metric']): r for r in rows(qfile)}
    if mfile.exists():
        m={(r['arm'],r['baseline'],r['group'],r['distance'],r['metric']): r for r in rows(mfile)}
    qmetrics={'correct_value_within_family':('pred4','accuracy'),'correct_value_16way':('pred16','accuracy'),
              'both_values_correct':('pred4','key_edit_success')}
    mmetrics={'correct_value_within_family':'accuracy', 'correct_value_16way':'acc16', 'both_values_correct':'key_both',
              'correct_requested_family_16way':'blind16_correct_rule_vocabulary'}
    res=[]
    for r in independent:
        key=r['arm'],r['control'],r['frequency'],r['distance']
        fields={'difference':'mean'}
        if r['track']=='qwen' and r['metric'] in qmetrics:
            other=q.get((*key,*qmetrics[r['metric']]))
            fields.update(lo='lo',hi='hi')
        elif r['track']=='micro' and r['metric'] in mmetrics:
            # Micro registration uses a different seed for its 1,000 bootstrap draws.
            other=m.get((*key,mmetrics[r['metric']]))
        else:
            continue
        if other is None:
            continue
        maxdiff=max(abs(float(r[a])-float(other[b])) for a,b in fields.items())
        res.append(dict(track=r['track'],arm=r['arm'],control=r['control'],scope=r['frequency'],
                        added_tokens=r['distance'],metric=r['metric'],compared=';'.join(fields),max_abs_difference=maxdiff,
                        concordant=maxdiff<=1e-12))
    return res


if __name__=='__main__':
    from data_training_audit import write_csv
    dest=ROOT.parent/'results'/'independent_controls'
    data=reconcile(dest.parent,dest)
    write_csv(dest/'metric_reconciliation.csv',data,tuple(data[0]))
    assert all(r['concordant'] for r in data)
    for track in ('micro','qwen'):
        print(track,sum(r['track']==track for r in data))
