"""Table lookups and cross-checks for figures, talks and teaching examples."""
from statcommon import *
import math
from html import escape
@functools.lru_cache(None)
def table(file):return csvread(file+'.csv')
def sel(file,**kw):return [r for r in table(file) if all(str(v)==r[k] for k,v in kw.items())]
def row(file,**kw):
    y=sel(file,**kw)
    assert len(y)==1,(file,kw,len(y))
    return y[0]
def num(r,q='mean'):return float(r[q])
def arr(r,fields='mean l95 h95'):return np.array([num(r,k) for k in fields.split()])
def pct(r,q='mean',d=1):return f'{100*num(r,q):.{d}f}%'
def gated(a,s,g,m='plain',which='l95'):
    return min(num(row('p0_semantics',model=a,step=s,mode=m,level=g,style=t),which) for t in ('A','B'))>.5
def p0(a,s,g,m='plain',sty='avg'):
    return row('p0_semantics',model=a,step=s,level=g,mode=m,style=sty)
def get_fmt(s,m,q='correct',g=3,k='full'):
    return row('format_effects',step=s,mode=m,score=k,quantity=q,level=g)
def fmtgap(s,m='fill',q='correct',g=3,k='full'):
    return row('format_gap',step=s,mode=m,score=k,quantity=q,level=g)
def getact(s,meas,g='G3',subset='all',mt=False):
    return row('matched' if mt else 'effects',model='full',layer=6,step=s,mode='plain',subset=subset,measure=meas,level=g)
def getq(t,meas,g):
    return row('effects',model='base',layer=t,step=61036,mode='plain',subset='all',measure=meas,level='G'+str(g))
def mv(t,k,g):
    return row('movement',model='base',layer=t,step=61036,mode='plain',item=k,level=g)
def getprobe(k,g,cond='std',s=61036,a='base'):
    return row('probes',model=a,step=s,condition=cond,obj=k,level=g)
def web(s,k,x='KF'):
    return row('web',step=s,replace=x,which=k)
def getbag(p,j='native',f='raw',k='K'):
    return row('bag_summary',panel=p,order=j,form=f,kind=k)
def tim(s=0):
    return [v for v in (3000,6000) if sel('format_effects',step=v,level=3,mode='fill',score='full')]
def slot(k,g=3,t=7):
    return row('slot_probes',model='base',step=61036,t=t,variant=k,level=g)
def readshare(r,what,s=61036,g=0):
    return row('shares',step=s,reader=r,level=g,action=what)
def getdose(r,op,s=61036,g=0,group='hi',dose='equal'):
    return row('dose',step=s,reader=r,level=g,group=group,op=op,dose=dose)
def split(s,which,g=3,q='correct',node=-1):
    return row('split_scores',step=s,level=g,node=node,mode='plain',which=which,quantity=q)
def rankrow(s,target,deck='hold',mode='plain',g=3,source='old'):
    return row('extra_effects',step=s,level=g,deck=deck,mode=mode,source=source,metric=target)
def snap(s=3000):
    examples=[x for x in readset('questions') if x['fold']=='hold']
    # Fixed by first bidirectional effects on both phrasings in the main comparison.
    z=np.load(J/f'slice_{s}_questions_plain_hold.npz')
    ids=z['fam'].reshape(8,32,2,3,2)[:,:,0,0,0].ravel()
    assert all(r['fam']==ids[i//2] for i,r in enumerate(examples))
    vals={k:margin(z,k).reshape(256,2,3) for k in ['m0','m63','m3','m60','m51','ref']}
    counters=[]
    for g in range(3):
        x,y=vals['m0'][...,g],vals['m63'][...,g]
        np.testing.assert_allclose((hit(y)-hit(x)).mean(),num(split(s,'update',g+1)),atol=1.e-10)
        for sign in [1,-1]:
            mask=(sign*x<0)&(sign*y>0)
            ok=ids[mask.all(1)]
            counters.append(dict(step=s,level=g+1,direction='gain' if sign==1 else 'loss',count=int(mask.sum()),trials=512,
               both=int(mask.all(1).sum()),either=int(mask.any(1).sum()),n=256,first=int(ok[0]) if len(ok) else '',ids=' '.join(str(i) for i in ok)))
    tab=[]
    examples0=[]
    for mode in ['plain','fill']:
        q=np.load(J/f'format_{s}_{mode}_action.npz')
        assert np.array_equal(q['fam'],z['fam'])
        acts={'L4':'old','L5':'new','native':'ref'}
        for name,key in acts.items():
            h=margin(q,key)
            for g in range(3):
                value=hit(h[...,g]).mean()
                np.testing.assert_allclose(value,num(get_fmt(s,mode,'correct',g+1),key if key!='ref' else 'full'))
        extra=['m0','m3','m60','m63','m51','ref'] if mode=='plain' else ['old','new','ref']
        for i,v in enumerate(examples):
            for g in range(3):
                common={**{k:v[k] for k in ('fam','leaf','style')},'step':s,'mode':mode,'level':g+1}
                j=i*6+2*g
                entry=common.copy()
                for name,key in acts.items():
                    probs=q[key][j:j+2,:]
                    d=probs[:,0]-probs[:,1]
                    entry[name]=d.mean()
                    entry[name+'_pos1']=d[0];entry[name+'_pos2']=d[1]
                    entry[name+'_gold']=probs[:,0].mean()
                    entry[name+'_wrong']=probs[:,1].mean()
                if mode=='plain':
                    entry.update(stem5_only=vals['m3'][i//2,i%2,g],outside5_only=vals['m60'][i//2,i%2,g],
                      prompt4_only=vals['m51'][i//2,i%2,g])
                    for op in ['b2','b5']:
                        entry[op]=(q[op][j:j+2,0]-q[op][j:j+2,1]).mean()
                tab.append(entry)
                if v['fam'] in (8,153,328) or v['fam'] in [w['first'] for w in counters if w['level']==3]:
                    examples0.append(dict(stem=v['stem'],**entry))
    return tab,counters,examples0

def additional():
    scores=[];by=[];picked=[];tag=[]
    for s in tim():
        a,b,c=snap(s);scores+=a;by+=b;picked+=c
        full=np.load(J/f'slice_{s}_questions_plain_hold.npz')
        for action in ['m0','m3','m60','m63','ref']:
            u=margin(full,action)
            for g in [0,1,2]:
                t=u[...,g];r=hit(t)
                tag.append(dict(step=s,label=action,level=g+1,total=512,correct=r.sum(),m=t.mean(),**stats(r.mean(-1))))
    for f,v in [('each',scores),('double_flip',by),('examples',picked),('four_cells',tag)]:
        if v:writecsv(f+'.csv',v)
    dose=[];shap=[]
    for a,s,t in [('base',61036,2),('base',61036,3)]+[('full',s,6) for s in tim()]:
        p=J/f'share_{key(a,s)}_{t}_web.npz'
        if not p.is_file():continue
        z=np.load(p)
        for group in ['hi','lo']:
            for var,x in [('erase',z['new']-z['erase_'+group]),('keepold',z['new']-z['keepold_'+group]),('gap',z['keepold_'+group]-z['erase_'+group])]:
                dose.append(dict(model=a,step=s,reader=t,group=group,op=var,unit='nat/target',**stats(x.mean(-1),1)))
        dp=J/f'dose_{key(a,s)}_{t}_web.npz'
        if dp.exists():
            q=np.load(dp)
            for group in ['hi','lo']:
                for name in ['erase','rotate','reverse','shift','protected']:
                    pfx=group+'_'+name+'_'
                    for k,x in [('edit',q['new']-q[pfx+'b']),('old',q['new']-q[pfx+'g']),('gap',q[pfx+'g']-q[pfx+'b'])]:
                        dose.append(dict(model=a,step=s,reader=t,group=group,op=name+'_'+k+'_equal',unit='nat/target',**stats(x.mean(-1),1)))
    if dose:writecsv('dose_effect.csv',dose)
    # Mean energies and agreement across real K domains. Non-overlapping 128-question blocks.
    for panel in ['m32','m24']:
        for order in ['native','scramble']:
            for form in ['raw','center']:
                for i,j in [(1,2),(2,4),(4,7)]:
                    block=sel('bag_blocks',panel=panel,order=order,form=form,i=i,j=j)
                    vals={k:np.array([num(r) for r in block if r['group']==k]) for k in ['subject','mixed','broad']}
                    d=vals['subject']-vals['mixed']
                    shap.append(dict(panel=panel,order=order,form=form,i=i,j=j,blocks=len(d),same=vals['subject'].mean(),broad=vals['broad'].mean(),mixed=vals['mixed'].mean(),
                      delta=d.mean(),low=d.min(),high=d.max(),values=' '.join('%.6f'%x for x in d)))
    writecsv('bag_range.csv',shap)
    # Monitor raw relative shifts against predeclared margins.
    print('steps',tim(),'examples',len(scores),'dose',len(dose))
if __name__=='__main__':additional()
