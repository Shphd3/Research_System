"""P2/G tests. Candidate for the natural margin analysis fixed using E's highest scoring wrong token."""
from analysis16 import *
from itertools import permutations
def shapley(z,add):
    def loss(active):
        off=''.join(str(k) for k in (7,8,9) if k not in active)
        return z['ce_omit'+off] if off else z['ce_ref']
    zt={t:0 for t in (7,8,9)}
    for seq in permutations([7,8,9]):
        for k,t in enumerate(seq):zt[t]+=(loss(seq[:k])-loss(seq[:k+1]))/6
    assert np.max(abs(sum(zt.values())-(loss([])-loss([7,8,9]))))<1e-7
    for k,v in zt.items():add('shap'+str(k),v)
    for i in [7,8,9]:
        for j in [7,8,9]:
            if j>i:add('shap'+str(i)+'minus'+str(j),zt[i]-zt[j])
def summary(case,split):
    with np.load(out/f'{case}_bridge_{split}.npz') as f:z={k:v.astype(float) for k,v in f.items()}
    y=z['target'];n=len(y)
    r=Table(case,split,n,y.size)
    add=r.add
    labels=[k[3:] for k in z if k.startswith('ce_')]
    for k,v in z.items():
        if k.startswith('g_'):add(k,v)
    add('native',z['ce_ref'])
    for k in labels:
        add('loss_'+k,z['ce_'+k]-z['ce_ref'])
        add('marginChange_'+k,z['margin_'+k]-z['margin_ref'])
        add('accuracy_'+k,z['top_'+k]==y)
    for typ in ['ce','margin']:
        def w(k):return z[typ+'_'+k]*(-1 if typ=='ce' else 1)
        def m(name,v):add(typ+'_'+name,v)
        for t in [7,8,9]:
            m('G'+str(t),w('full'+str(t))-w('none'+str(t)))
        for t in ['7','9']:
            m('G8minus'+t,(w('full8')-w('none8'))-(w('full'+t)-w('none'+t)))
        for k in labels:
            if k.startswith(('fill','match','write')):m('overNone_'+k,w(k)-w('none8'))
        for prefix in ['', 'clamp']:
            a,b,c,d,e=[w(prefix+k) for k in 'ABCDE']
            for key,value in dict(renew=a-b,renewNoFFN=c-d,ffn=a-c,ffnOld=b-d,interact=a-b-c+d,gate=d-e,all=a-e,ffnVsRead=b-c).items():
                m(prefix+key,value)
        m('lateResponse',(w('A')-w('B'))-(w('clampA')-w('clampB')))
        m('lateFFN',(w('A')-w('C'))-(w('clampA')-w('clampC')))
        m('gateEffect',w('A')-w('oldgate8'))
        m('readAtOldGate',w('oldgate8')-w('oldgate7'))
        m('reuseMinusDrop',w('reuseV0')-w('noV0'))
        m('withinVsMass',w('fillmass7')-w('fillwithin7'))
        m('sameVsDiff',w('filldiff7')-w('fillsame7'))
    shapley(z,add)
    count=[]
    for tag in ['E','B','C','D','direct7','none8','match7','fill7','clampE','clampB']:
        a='direct8' if tag=='direct7' else ('clampA' if tag.startswith('clamp') else 'A')
        right=z['top_'+a]==y;before=z['top_'+tag]==y
        passed=before&right;ce=z['ce_'+a]<z['ce_'+tag]
        stats={'corrected':right&~before,'spoiled':before&~right,'both':passed,'confidence_up':passed&ce,'neither':~before&~right}
        for m,v in stats.items():add(tag+'_'+m,v)
        add(tag+'_net',right.astype(float)-before)
        count.append(dict(case=case,split=split,before=tag,after=a,n=y.size,**{k:int(v.sum()) for k,v in stats.items()}))
    dump(f'{case}_bridge_counts_{split}.csv',count)
    g=r.finish()
    dump(f'{case}_bridge_{split}.csv',g)
    keyout=['ce_G7','ce_G8','ce_G9','ce_G8minus7','ce_G8minus9','g_hsame78','g_dc78','g_htv78','g_aqcos78','loss_match7','loss_write7','loss_fillentropy','loss_fillwithin7','loss_fillmass7','loss_noV0','loss_reuseV0','loss_reuseF','loss_full7','loss_none8','ce_ffn','ce_interact','ce_all','ce_gate','ce_renewNoFFN','shap7','shap8','shap9','ce_gateEffect']
    print(case,split)
    for x in g:
        if x['metric'] in keyout:print(x['metric'],*(round(x[k],6) for k in ('est','lo','hi')))
    print(count[0])
if __name__=='__main__':
    summary(*sys.argv[1:3])
