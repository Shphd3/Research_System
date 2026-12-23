from stats import *
o,l=map(Path,sys.argv[1:3])
facts=json.loads((o/'facts.json').read_text())
one=[r for r in facts if r['task']=='one']
two=[r for r in facts if r['task']=='two']
def lab(panel):return np.array([r['correct'] for r in panel])
y=lab(one);i=np.arange(len(y));z=lab(two);j=np.arange(len(z))
same=np.array([len(r['ids']) for r in one])
match=same==same[i^1]
assert match.reshape(64,16).all(1).sum()==16
w0={g:weights(g) for g in [16,64]}
def group(x):return x.reshape(-1,16).mean(1)
def cmp(m,ref='A'):return m[ref]
results=[];paths=[];bias=[];ex=[];perf=[];allok=True
for case in SCENARIOS:
    if not (o/f'delta_{case}.npz').exists():
        allok=False;continue
    data={k:v.astype('f8') for k,v in np.load(o/f'delta_{case}.npz').items()}
    old=dict(np.load(o/f'{case}_one.npz'));r=dict(np.load(o/f'{case}_two.npz'))
    for k in ['D','F','E','att_opp','att_syn','att_rnd','moe_opp','moe_syn','moe_rnd']:
        data[k]=old[k].astype('f8')
    perf+=ci({a:group(data[a]) for a in ['length','energy','rel_norm']},w0[64],case=case)
    for a in range(2):
        m=r['A'][j,a,z]-r['A'][j,a,z^1]
        assert all(two[b]['text'].split('. The ')[0]==two[b^9]['text'].split('. The ')[0] for b in j)
        bias.append(dict(case=case,lex=a,questions=len(m),pairs=len(m)//2,correct=(m>0).sum(),same_prompt_new_time=((m>0)&(m[j^9]>0)).sum()//2,switch=((m>0)&(m[j^1]>0)).sum()//2))
        v={k:u[:,a] for k,u in data.items() if u.ndim==3}
        t={k:r[i,y] for k,r in v.items()};d={k:r[i,y^1] for k,r in v.items()}
        rest={k:(r.sum(-1)-t[k]-d[k])/6 for k,r in v.items()};gap={k:t[k]-d[k] for k in v}
        ce={k:-np.logaddexp(data[k][i,0,y],data[k][i,1,y]) for k in v}
        for filt,pick in [('all',np.ones(1024,bool)),('same_length',match)]:
            count=pick.sum();ng=count//16
            meta=dict(case=case,lex=a,substrate=filt,groups=ng,n=count)
            w=w0[ng]
            for name in ['A','parallel','perp','V0','source','D','F','E','B']:
                for ref in (['A','B'] if name not in ['A','B'] else ['B'] if name=='A' else ['raw']):
                    m=gap[name]
                    g=gap[ref] if ref!='raw' else 0.
                    ms={'C':m-g,'acc':(m>0)*1.-(g>0),'ce_alias':ce[name]-(ce[ref] if ref!='raw' else 0.),'pref':np.abs(m-m[i^1])*.5-(np.abs(g-g[i^1])*.5 if ref!='raw' else 0.)}
                    paths+=ci({k:group(h[pick]) for k,h in ms.items()},w,**meta,branch=name,vs=ref)
            for mode in ['att','moe','delta','query','bank']:
                donor=mode+'_opp'
                for ref in ['syn','rnd','native']:
                    b=mode+'_'+ref if ref!='native' else 'A'
                    mv=(gap[b]-gap[donor])
                    diff=dict(gap=mv,absolute=d[donor]-d[b],other=d[donor]-d[b]-rest[donor]+rest[b],
                              selfp=t[donor]-t[b],wins=((gap[donor]<0)&(gap[b]>0))*1.,loss=((gap[donor]>0)&(gap[b]<0))*1.)
                    results+=ci({k:group(q[pick]) for k,q in diff.items()},w,**meta,mode=mode,vs=ref)
            if case in ['base-6000','base-15259','full-6000','full-15259'] and filt=='all':
                for ix in [0,1,256,257,512,513,768,769]:
                    ex.append(dict(case=case,lex=a,row=ix,clue=one[ix]['g'],label=y[ix],text=one[ix]['text'],**{k:s[ix] for k,s in gap.items()}))
        print(case,a,*['%s=%.4f'%(k,gap[k].mean()-gap['B'].mean()) for k in ['A','parallel','perp','V0','source']],*[k+' %.4f'%(gap[k+'_syn']-gap[k+'_opp']).mean() for k in ['delta','query','bank']],flush=True)
for file,rows in [('transfer',results),('decomp',paths),('examples',ex),('by_time',bias),('energy',perf)]:write((l if allok else o)/(file+'.csv'),rows)
