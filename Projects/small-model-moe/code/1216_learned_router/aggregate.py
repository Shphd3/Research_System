"""Summaries use worlds as independent units. Choice uses only the registered training criterion."""
from collections import defaultdict
import json
import sys
import numpy as np
from scipy.stats import t

from panels import ROOT


def gather(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[(r['case'],r['seed'])].append(r)
    return dict(grouped)


def pick(rows,arm):
    return min(rows,key=lambda r:(r['train'][arm]['select'],r['init']))


def paired(a,b):
    d=(np.asarray(a)-np.asarray(b))*100
    half=d.std(ddof=1)*t.ppf(.975,len(d)-1)/np.sqrt(len(d))
    return np.array([d.mean(),d.mean()-half,d.mean()+half])


def summary(rows):
    worlds=gather(rows)
    for case in sorted(set(k[0] for k in worlds)):
        trials=[w for k,w in worlds.items() if k[0]==case]
        print(case,len(trials),'worlds x',len(trials[0]),'starts')
        print('arm          avg    low  bestT  worstT   norm   split  same   diff  oracle  unpair reset shuffle    2   3   seen')
        for name in trials[0][0]['train']:
            chosen=[pick(w,name)['results'][name] for w in trials]
            allvalues=[r['results'][name]['new']['tail'] for w in trials for r in w]
            first=[v['new']['tail'] for v in chosen]
            vals=[np.mean(allvalues),min(allvalues),np.mean(first),min(first)]
            vals += [np.mean([v['new'][k] for v in chosen])
                      for k in ('normal','distinct','same','different','any_correct')]
            vals += [np.mean([v[k]['tail'] for v in chosen]) for k in ('unpair','reset','shuffle','2','3','seen')]
            print(f"{name:10s} "+' '.join(f'{v:5.3f}' for v in vals))


if __name__=='__main__':
    summary(json.loads((ROOT/sys.argv[1]/'results.json').read_text()))
