from aggregate import gather, pick, paired, ROOT
import numpy as np
import json,sys


def summary(rows):
    worlds=gather(rows)
    for case in sorted(set(k[0] for k in worlds)):
        trials=[w for k,w in worlds.items() if k[0]==case]
        print(case,len(trials),'worlds x',len(trials[0]),'starts')
        print('arm          avg   low      sel    min   norm  split  same   diff  oracle  byp    cg  useful shuffle reset swap  style swrate stray')
        for name in trials[0][0]['train']:
            chosen=[pick(w,name)['results'][name] for w in trials]
            allvalues=[r['results'][name]['new']['tail'] for w in trials for r in w]
            first=[v['new']['tail'] for v in chosen]
            vals=[np.mean(allvalues),min(allvalues),np.mean(first),min(first)]
            vals += [np.mean([v['new'][k] for v in chosen])
                      for k in ('normal','distinct','same','different','any_correct','bypass','common_gate','useful')]
            vals += [np.mean([v[k]['tail'] for v in chosen]) for k in ('shuffle','reset')]
            if 'swap' in chosen[0]:
                vals += [np.mean([v[k][c] for v in chosen]) for c in ('tail','switch') for k in ('swap','style')]
            print(f"{name:10s} "+' '.join(f'{v:5.3f}' for v in vals))


if __name__=='__main__':
    summary(json.loads((ROOT/sys.argv[1]/'results.json').read_text()))

