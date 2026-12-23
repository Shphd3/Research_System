"""S5. The label continuations stay identical; only the prompt cue and cache source change."""
from runner21 import *
from tasks import labels,enc
from statcommon import margin,hit,stats,writecsv,pack
from decompose21 import auc_boot,svalues,bdetail
filler={9:'Read the problem and identify the topic.',12:'Read the question carefully and identify its main topic area.',
        13:'Read the question carefully and identify its main academic subject area.'}
words=[['history','world history','modern European history','early modern European history'],
       ['music','folk music','American popular music','traditional American folk music']]
class Variant(Tasks):
    def __init__(self,mode):
        super().__init__('questions','nocue' if mode=='short' else 'plain','hold')
        self.reg=[];self.mode=mode
        old=list(self.ex)
        for ix,(g,f,w,o,pref,opts,l) in enumerate(old):
            assert opts[0][0]!=opts[1][0]
            if mode=='short':self.reg.append(None);continue
            x,y=labels(f//64,g)
            side=(f//64>>(2-g))%2
            if o:x,y=y,x
            a0='\nPossible topics: '
            cue=a0+x+' or '+y+'.'
            ending='\nThis problem is about'
            assert pref[l:]==enc(cue+ending)
            if mode=='fill':cue='\n'+filler[len(enc(cue))]
            if mode=='foil':
                a=words[side^o][len(enc(' '+x))-1];b=words[1^side^o][len(enc(' '+y))-1]
                assert len(enc(' '+x))==len(enc(' '+a)) and len(enc(' '+y))==len(enc(' '+b))
                cue=a0+a+' or '+b+'.'
            p=pref[:l]+enc(cue+ending)
            assert len(p)==len(pref)
            self.ex[ix]=(g,f,w,o,p,opts,l)
            r=np.zeros(len(p),np.int8)
            if mode=='plain':
                a=l+len(enc(a0[:-1]));bot=len(enc(' '+x))
                b=a+bot+1
                assert p[a:a+bot]==enc(' '+x)
                assert p[b:b+len(enc(' '+y))]==enc(' '+y)
                r[l:a]=1;r[a:]=3;r[a:a+bot]=2;r[b:b+len(enc(' '+y))]=2
                assert p[b-1]==enc(' or')[0]
            self.reg.append(r)
        self.r=[(self.ex[ix][4]+list(x[t+1:]),t,l,ix) for x,t,l,ix in self.r]
        for ix,(x,t,l,j) in enumerate(self.r):
            assert tuple(x[:t+1])==tuple(self.ex[j][4])
            assert len(x)>=t+1
            assert len([v for v in self.req[ix] if v[0]==t])>0
            if mode=='plain':assert set(self.reg[j])=={0,1,2,3}

def dst(s,m,arm='action'):
    return J/f'format_{s}_{m}_{arm}.npz'
def gather(out,k,task,b,n,h):
    for variant in [k,k+'_first']:
        buf=out.setdefault(variant,task.empty())
        if variant==k:
            lp=b.score(n,h)
            np.add.at(buf,b.targets,lp)
        else:
            sel=(b.t==b.end[b.k]).cpu().numpy()
            np.add.at(buf,b.targets[sel],lp[sel])

def run_one(n,f,s,mode,arm):
    dest=dst(s,mode,arm)
    if dest.exists():return
    task=Variant(mode)
    out={};freq=np.zeros((len(task.ex),2),'i')
    if arm=='action':assert (G/'format_gate.csv').exists() and all(dst(s,md,'gate').exists() for md in ['fill','foil'])
    first=time.monotonic()
    for i,b in enumerate(task.batches()):
        sel=(b.t==b.end[b.k]).cpu().numpy()
        np.add.at(freq.ravel(),b.targets[sel],1)
        if arm=='gate':
            x=f(n,b.x)
            if i==0:err=validate(n,f,'full',b,x)
            gather(out,'ref',task,b,n,x)
            continue
        p=Replay(n,b.x)
        if i==0:err=validate(n,f,'full',b,p.true)
        gather(out,'ref',task,b,n,p.true)
        def score(tag,k,v):gather(out,tag,task,b,n,p.suffix({6:(k,v)}))
        k4,f4=p.mem[4];k5,f5=p.mem[5]
        score('old',k4,f4);score('new',k5,f5)
        if mode=='plain':
            masks=np.zeros((len(b.x),p.t),'i')
            for j,r in enumerate(b.ei):
                x=task.reg[r]
                masks[j,:len(x)]=x
            block=gpu(masks)[:,None,:,None]
            for j in range(7):
                live=((block==0)|(((1<<(block-1).clamp_min(0))&j)>0))
                score('b'+str(j),torch.where(live,k5,k4),torch.where(live,f5,f4))
            for name,m in [('name',block==2),('rest',(block==3)|(block==1))]:
                score(name+'_K',torch.where(m,k4,k5),f5)
                score(name+'_F',k5,torch.where(m,f4,f5))
        del p
        if i%10==0:print(s,mode,arm,i,flush=True)
    assert (freq==1).all()
    v={k:u.reshape(-1,2) for k,u in out.items()}
    assert all(np.isfinite(y).all() and (y<0).all() for y in v.values())
    guard=0.
    if mode in ['fill','foil']:
        if arm!='gate':guard=np.max(abs(v['ref']-np.load(dst(s,mode,'gate'))['ref']))
    else:
        old=np.load(J/f"slice_{s}_questions_{'plain' if mode=='plain' else 'nocue'}_hold.npz")
        for k,source in [('old','m0'),('new','m63'),('ref','ref')]+([('b0','m51')] if mode=='plain' else []):
            guard=max(guard,np.max(abs(old[source]-v[k])))
    assert guard<1.e-4,guard
    save(dest,dict(**v,**task.meta(),errs=err,guard=guard))
    print('saved',dest.name,'peak',guard,'time',round(time.monotonic()-first,1),flush=True)

def gate():
    r=[]
    for s in [3000,6000]:
        for mode in ['fill','foil']:
            file=dst(s,mode,'gate')
            if not file.exists():continue
            x=np.load(file)
            assert max(x['errs'])<1.e-4
            for name in ['ref','ref_first']:
                m=margin(x,name)
                for g in range(3):
                    y=hit(m[...,g]);a,b=[stats(y[...,t]) for t in [0,1]]
                    row=dict(step=s,mode=mode,qty=name,level=g+1,first=a['mean'],second=b['mean'],al=a['l95'],bl=b['l95'],
                      passes=min(a['l95'],b['l95'])>.50,**stats(y.mean(-1)))
                    if name=='ref':print(s,mode,g+1,*[round(100*row[t],1) for t in ['first','second','al','bl']],row['passes'])
                    r.append(row)
    writecsv('format_gate.csv',r)

def tables():
    grid=[];alloc=[];comp=[]
    for s in [3000,6000]:
        h={}
        for m in ['plain','short','fill','foil']:
            p=dst(s,m)
            if not p.exists():continue
            a=np.load(p)
            assert max(a['errs'])<1.e-4 and a['guard']<1.e-4
            for length,suf in [('full',''),('first','_first')]:
                for g in [0,1,2]:
                    rows={k:margin(a,k+suf)[...,g] for k in ['ref','new','old']}
                    if m=='plain':rows.update({k:margin(a,k+suf)[...,g] for k in ['b'+str(j) for j in range(7)]+['name_K','name_F','rest_K','rest_F']})
                    info=dict(step=s,mode=m,score=length,level=g+1)
                    for qty,fun in [('margin',lambda x:x),('correct',hit),('auc',lambda x:auc_boot(x,g))]:
                        d={k:fun(v) for k,v in rows.items() if qty!='auc' or k in ['ref','new','old']}
                        est=(lambda x:dict(n=256,**bdetail(x))) if qty=='auc' else (lambda x:stats(x.mean(-1)))
                        avg=(lambda x:x[0]) if qty=='auc' else np.mean
                        value=d['new']-d['old']
                        h[m,length,g,qty]=value
                        grid.append(dict(**info,quantity=qty,full=avg(d['ref']),old=avg(d['old']),new=avg(d['new']),**est(value)))
                        if m!='plain':
                            gap=h['plain',length,g,qty]-value
                            comp.append(dict(**info,quantity=qty,**est(gap)))
                        elif qty!='auc':
                            arr=np.stack([d['b'+str(j)] for j in range(7)]+[d['new']])
                            sv=svalues(arr,3)
                            for tag,z in [('lead',sv[0]),('names',sv[1]),('rest',sv[2]),('total',arr[-1]-arr[0]),('names_only',d['b2']-d['b0']),
                               ('names_last',d['new']-d['b5']),('other_only',d['b5']-d['b0']),('interaction',d['new']-d['b5']-d['b2']+d['b0'])]+[
                                 ('replace_'+q,d['new']-d[q]) for q in ['name_K','name_F','rest_K','rest_F']]:
                                alloc.append(dict(**info,quantity=qty,which=tag,**est(z)))
    for fname,data in [('format_effects',grid),('format_gap',comp),('format_alloc',alloc)]:
        writecsv(fname+'.csv',data)
        for r in data:
            if r['level']==3 and r['quantity']=='margin' and (r['score']=='full' or fname=='format_effects'):
                print(r['step'],fname,r['mode'],r['score'],r.get('which',''),*[round(r[v],5) for v in ['mean','l95','h95']])
@torch.no_grad()
def run(s,arm):
    init()
    n,f=load('full',s)
    for m in (['fill','foil'] if arm=='gate' else ['plain','short','fill','foil']):run_one(n,f,s,m,arm)
    if arm=='gate':gate()
    else:tables()
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),sys.argv[2])
    else:gate();tables()
