from depthstats22 import *
def pool():
    rows={}
    for p in read('depth_probes'):
        step,t=p['step'],p['t']
        a=rows.setdefault((step,t),dict(model=p['model'],step=step,layer=t))
        name=p['kind']+'_'+p['mode']+p['level'];assert name not in a
        a[name]=float(p['acc'])
    assert len(rows)==65 and all(len(x)==27 for x in rows.values())
    bags=read('depth_bags')
    for s in {step for step,t in rows}:
        hh=read('hidden'+s)
        for t in {j for i,j in rows if i==s}:
            for f in ('raw','center'):
                x=[r for r in hh if r['t']==t and r['form']==f];assert len(x)==5
                vals=dict(step=s,kind='X',t=t,form=f)
                for k in ('same','other','inband'):
                    v=[float(u[k]) for u in x];vals.update({k:np.mean(v),k+'_min':min(v),k+'_max':max(v)})
                bags.append(vals)
    output('all_bags',bags)
    for p in bags:
        a=rows[p['step'],p['t']]
        for k in ('same','other','inband'):a[p['kind']+'_'+p['form']+'_'+k]=float(p[k])
    assert len(bags)==520
    for p in read('depth_weights'):rows[p['step'],p['t']]['w'+p['source']]=float(p['weight'])
    for p in read('depth_no0'):rows[p['step'],p['t']]['no0_std'+p['level']]=float(p['accuracy'])
    for p in read('depth_no0_web'):
        rows[p['step'],p['t']].update(no0_nll=float(p['mean']),nweb=int(p['n']))
    for step in ('6000','3000','61036'):
        for p in read('identity'+step):
            rows[step,p['object'][1:]][p['object'][0]+'_'+p['task']]=float(p['mean'])
    for (s,t),a in rows.items():
        if t=='0':a['w0']=1.
        else:assert abs(a['no0_std3']-a['F_std3']-float(next(p for p in read('depth_no0') if p['step']==s and p['t']==t and p['level']=='3')['mean']))<1e-5
        assert abs(sum(v for k,v in a.items() if k.startswith('w'))-1)<1e-5
    keys=list(dict.fromkeys(k for r in rows.values() for k in r))
    output('inventory',[{k:r.get(k,'') for k in keys} for r in rows.values()])
def sources():
    a=[]
    def include(m,s,p,reader,source,mem,ref,z):
        a.append(dict(model=m,step=s,sample=p,reader=reader,source=source,change=mem,baseline=ref,**z))
    for panel in ['main','hold']:
        z=np.load(W.parent/'1222_stage_write'/f'{panel}_raw.npz')
        for j,src in [(2,1),(4,2),(7,4)]:
            for t in range(j,(j//3)*3+4):
                for key in ['K','F','KF']:
                    v=z[f'n_one{j}_{t}_{key}'].astype(float)-z['ref']
                    include('base',61036,panel,t,src,key,j,stats(v.mean(1)))
    for r in read('depth_effects'):
        j=int(r['stage']);k=r['action']
        if k not in ('A','D','Fa','Fb','KFa','KFb'):continue
        include('full',r['step'],'web',j+2,j+int(k in ('D','Fb','KFb')),'K' if len(k)==1 else k[:-1],j+2,{p:r[p] for p in ['n','mean','lo','hi']})
    output('read_costs',a)
def contrast():
    out=[];q=[]
    for s in (6000,3000):
        z=np.load(W/f'question{s}.npz')
        def margin(k):
            a=z[k].astype(float)
            return (a[:,0]-a[:,1]).reshape(8,32,2,3,2).mean(-1)
        for g in range(3):
            nat=margin('E')[...,g]
            for l in (0,1):
                y=nat[...,l]>0
                q.append(dict(step=s,level=g+1,style=l,hits=y.sum(),**stats(y)))
            for a in '147':
                v=(margin(a+'swap')-margin(a+'insert'))[...,g].mean(-1)
                out.append(dict(step=s,task=g+1,stage=a,analysis='topic',**stats(v.mean(-1))))
                out.append(dict(step=s,task=g+1,stage=a,analysis='family',**stats(v)))
    output('qstyle',q);output('qcompare',out)
if __name__=='__main__':sources();contrast();pool()
