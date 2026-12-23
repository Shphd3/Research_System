from depth22 import *
from probes21 import readout
import statcommon as sc
from geom21 import prior,withindif,calc
import slot21
def table(x):return list(csv.DictReader(open(Path(os.environ['SG'])/(x+'.csv'))))
arms=[('base',61036)]+[('full',i) for i in [100,250,500,1000,3000,6000]]
def labels0():
    pr={(r['model'],int(r['step']),r['condition'],r['obj'],int(r['level'])):r for r in table('probes') if r['condition'] in ['std','last']}
    result=[];topics=[]
    for arm,step in arms:
        l=[0,1,2,4,7] if arm=='base' else list(range(10))
        path=J/f'feats_{arm}_{step:06}.npz'
        z=np.load(path)
        for t in l:
            for kind in 'KVFX':
                k=kind+str(t)
                for cond in ['std','last']:
                    got=(arm,step,cond,k,1) in pr
                    if not got:hit=sc.hit(readout(z[k+'_end']))
                    for lev in range(1,4):
                        if got:
                            x=pr[arm,step,cond,k,lev];p=[float(x[n]) for n in ['mean','l95','h95']]
                        else:
                            a=sc.stats(hit[...,lev-1].mean(-1));p=[a[n] for n in ['mean','l95','h95']]
                        result.append(dict(model=arm,step=step,t=t,kind=kind,mode=cond,level=lev,acc=p[0],lo=p[1],hi=p[2],source='E21' if got else 'new_from_E21'))
        if step<3000:continue
        slot=np.load(J/f'slot_read_{arm}_{step:06}.npz')
        nat,alt=[sc.margin(slot,k)[...,2] for k in ('native','no0')]
        for j in range(8):
            topics.append(dict(arm=arm,step=step,topic=j,correct=int((nat[j]>0).sum()),no0=int((alt[j]>0).sum()),ntexts=64,**stats((alt[j]-nat[j]).mean(1))))
        print(arm,step,len(result),flush=True)
    csvout('depth_probes',result);csvout('depth_topics',topics)
def more():
    init()
    for arm,step in arms:
        n,f=load(arm,step)
        if step<3000:
            slot21.J=W
            link=W/f'feats_{arm}_{step:06}.npz'
            if not link.exists():link.symlink_to(J/link.name)
            slot21.features(n,f,arm,step)
        x=gpu(np.load(J/'bag_base_061036_m32_native.npz')['ids'])
        z=collections.defaultdict(list)
        for part in x.split(128):
            p=Replay(n,part)
            for t in p.v:
                for tag,value in [('K',p.mem[t][0]),('V',p.v[t]),('F',p.mem[t][1])]:
                    if arm=='base' and tag=='K':continue
                    if tag=='F' and t==0:continue
                    z[tag+str(t)].append(value.cpu().numpy())
            del p
        # Missing historical positions. One reader only, native K and unchanged following readers.
        if step<3000:
            mod=collections.defaultdict(list)
            for part in gpu(np.load(W/'pages.npy')[:128]).split(32):
                p=Replay(n,part[:,:-1])
                def add(k,h):mod[k].append(-n.head(n.nf(h[:,-32:])).log_softmax(-1).gather(-1,part[:,-32:,None]).squeeze(-1).cpu().numpy())
                add('E',p.true)
                for t in range(1,10):add('no0_'+str(t),p.suffix({t:(p.mem[t][0],mixes(p,t)[0]['no0'])}))
                for t in (3,6,9):
                    for q,letter in [(t-2,'a'),(t-1,'b')]:
                        k,fv=p.mem[t];ko,fo=p.mem[q]
                        for name,kv in [(('A' if letter=='a' else 'D'),(ko,fv)),('F'+letter,(k,fo)),('KF'+letter,(ko,fo))]:
                            add(str(t-2)+name,p.suffix({t:kv}))
                del p
            save(W/f'depth{step}.npz',{k:np.concatenate(v) for k,v in mod.items()})
        save(W/f'mmlu{step}.npz',{k:np.concatenate(v) for k,v in z.items()})
        print('mmlu',step,flush=True)
def slots():
    w=[];s=[]
    for arm,step in arms:
        these=[a for a in table('slot_weights') if a['model']==arm and int(a['step'])==step]
        if these:
            w.extend([{k:a[k] for k in ['model','step','t','source','weight']} for a in these])
            for a in table('slot_probes'):
                if a['model']==arm and int(a['step'])==step and a['variant']=='no0':
                    s.append({k:a[k] for k in ['model','step','t','level','accuracy','mean','l95','h95']})
        else:
            a=np.load(W/f'slot_{arm}_{step:06}.npz')
            for t in range(1,10):
                for j,g in enumerate(a['weights'+str(t)].mean((0,1))):w.append(dict(model=arm,step=step,t=t,source=j,weight=g))
                y,x=[sc.hit(readout(a[k+str(t)])) for k in ('no0','native')]
                for j in range(3):
                    d=sc.stats((y-x)[...,j].mean(-1))
                    s.append(dict(model=arm,step=step,t=t,level=j+1,accuracy=y[...,j].mean(),**{k:d[k] for k in ('mean','l95','h95')}))
    csvout('depth_weights',w);csvout('depth_no0',s)
def job(g):
    step,k=g
    z=np.load(W/f'mmlu{step}.npz')[k];rng=prior()
    a=[]
    for draw in range(5):
        idx=dict(rng.assignments(32,20,1223090+draw))['subject'][:,::20]//20
        raw=z[idx].transpose(0,2,1,3,4).reshape(64,4,160,128)
        p=calc(raw.astype('d'))
        for form in ['raw','center']:
            a.append(dict(step=step,kind=k[0],t=int(k[1:]),draw=draw,form=form,**withindif(p[form])))
    return a
def overlap():
    from concurrent.futures import ProcessPoolExecutor
    jobs=[(step,k) for arm,step in arms for k in np.load(W/f'mmlu{step}.npz').files]
    a=[]
    for r in table('bag_depth_runs'):
        if r['panel']=='m32' and r['order']=='native':
            a.append(dict(step=61036,kind='K',t=int(r['layer']),draw=int(r['draw']),form=r['form'],**{k:float(r[k]) for k in ('same','other','inband')}))
    with ProcessPoolExecutor(5) as pool:
        for j,vals in enumerate(pool.map(job,jobs)):
            if j%15==0:print('overlap',j,len(jobs),flush=True)
            a.extend(vals)
    a+=[dict(x,kind='F') for x in a if x['kind']=='V' and x['t']==0]
    csvout('depth_mmlu',a)
if __name__=='__main__':
    for k in sys.argv[1:]:globals()[k]()
