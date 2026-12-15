from data import *
from scipy.optimize import milp, LinearConstraint,Bounds
from scipy.sparse import lil_matrix

def eligible(keys):
    rows=[]
    for key in keys:
        candidates=content(OUT/(key+'_candidates.jsonl'))
        scores={m:{r['id']:r['scores'] for r in content(OUT/f'{key}_screen_{m}.jsonl')} for m in BASE}
        if any(len(s)!=len(candidates) for s in scores.values()):raise ValueError('Screen incomplete '+key)
        for r in candidates:
            s={m:d[r['id']] for m,d in scores.items()};r['scores']=s
            if all(z[0]<0 for z in s.values()):r['group']='wrong'
            elif all(z[0]>0 for z in s.values()):r['group']='correct'
            else:r['group']='mixed'
            rows.append(r)
    return rows
def proof():
    rows=eligible(['proof','extra'])
    rows=[r for r in rows if r['mode']=='A' or not r['query'].endswith('.')]
    wrong=[r for r in rows if r['group']=='wrong'];correct=[r for r in rows if r['group']=='correct']
    edges=[]
    for w in wrong:
        for c in correct:
            if w['doc']==c['doc'] or w['depth']!=c['depth'] or w['mode']!=c['mode']:continue
            gap=max(abs(w['audit'][m]['distance'][0]-c['audit'][m]['distance'][0]) for m in BASE)
            if gap<=2:edges.append((w,c,gap))
    cons=[('total',30,30)]+[(f'doc:{v}',0,1) for v in sorted({r['doc'] for w,c,g in edges for r in (w,c)})]+[(f'depth:{d}',7,14) for d in (2,3,5)]+[('mode:A',9,20)]
    idx={k:i for i,(k,_,_) in enumerate(cons)}
    M=lil_matrix((len(cons),len(edges)))
    costs=[]
    for j,(w,c,g) in enumerate(edges):
        for k in ['total','doc:'+w['doc'],'doc:'+c['doc'],'depth:'+str(w['depth'])]+(['mode:A'] if w['mode']=='A' else []):M[idx[k],j]=1
        costs.append(.2*g-sum(2*(r['source_split']=='holdout')+.25*(r['source_split']=='discovery') for r in (w,c))+int(sha_id(w['id']+c['id'])[:6],16)/16**6*.015)
    sol=milp(costs,integrality=np.ones(len(edges)),bounds=Bounds(0,1),constraints=LinearConstraint(M.tocsr(),[v[1] for v in cons],[v[2] for v in cons]),options={'time_limit':45})
    if sol.x is None:raise ValueError(str(sol))
    panel=[]
    for j in np.where(sol.x>.5)[0]:
        w,c,g=edges[j]
        for r in (w,c):r['matched_pair']=len(panel)//2;r['reference_gap']=g;panel.append(r)
    if len(panel)!=60:raise ValueError('Missing paired samples')
    save_jsonl(OUT/'proof_panel.jsonl',panel);return panel
def sha_id(id):return hashlib.sha256(id.encode()).hexdigest()
def natural():
    candidates=eligible(['natclean'])
    candidates=[r for r in candidates if min(s[0] for s in r['scores'].values())<0]
    # Prefer concordant errors within each source, without using causal responses to select.
    candidates.sort(key=lambda r:(r['group']!='wrong',sha_id(r['id'])))
    panel=[];seen=set()
    for r in sorted(candidates,key=lambda r:r['gold']):
        if sum(item['gold']==r['gold'] for item in panel)>=15:continue
        if r['family'] in seen:continue
        if r['source_row'] in {550,2913} and 'case 1' in r['source_text'].lower():continue
        seen.add(r['family']);panel.append(r)
        if len(panel)==30:break
    save_jsonl(OUT/'natural_panel.jsonl',panel);return panel
if __name__=='__main__':
    group=sys.argv[1];rows=proof() if group=='proof' else natural()
    print(group,len(rows),Counter(r['group'] for r in rows),Counter(r['mode'] for r in rows),len(set(r['family'] for r in rows)))
