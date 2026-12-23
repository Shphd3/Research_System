from analysis16 import *
def terms(w):
    v={}
    for r in ['7','8','9']:
        for area in ['word','amt','full']:
            for typ,own,other in [('','own','other'),('alt','phrase','alt')]:
                pre='r'+r+area
                n=pre+typ
                for q in '789':
                    x=w[pre+q+own];z=w[pre+q+other]
                    pp=x[::2];aa=x[1::2];pa=z[::2];ap=z[1::2]
                    v[n+'I'+q]=pp-aa
                    v[n+'S'+q]=.5*(pp-pa+ap-aa)
                    v[n+'R'+q]=.5*(pp+pa-ap-aa)
                    v[n+'asked'+q]=pp-pa
                for l in ['I','S','R','asked']:
                    for a,b in [('7','8'),('8','9')]:
                        v[n+l+a+b]=v[n+l+b]-v[n+l+a]
    return v
def run(p):
    case,tag=p.stem.split('_triple_')
    with np.load(p) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    meta=json.loads((out/(tag+'.json')).read_text());j=np.arange(len(meta));ids=np.array([q['t'] for q in meta])
    t=Table(case,tag,24,len(j)//2)
    mg={k:x[j,ids]-x[j,ids^1] for k,x in z.items()}
    lp={k:x[j,4+ids] for k,x in z.items()}
    for label,w in [('m',mg),('lp',lp)]:
        for key,value in terms(w).items():t.add(label+'_'+key,value)
    rs=t.finish();dump(p.stem+'.csv',rs)
    print(p.stem,' '.join(q['metric']+' %.5f [%.5f,%.5f]'%(q['est'],q['lo'],q['hi']) for q in rs if q['metric'] in ['m_r7wordS7','m_r8wordS7','m_r8wordS8','m_r9wordS9','m_r7fullS7','m_r8fullS8']))
if __name__=='__main__':
    for p in sorted(out.glob('*_triple_*.npz')):run(p)

