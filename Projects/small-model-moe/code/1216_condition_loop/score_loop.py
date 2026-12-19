"""Reconstruct rates directly from per-question tokens, row IDs, and QK logits.
No item/variant is counted as another random seed.
"""
from measure import *
def rates(pred,y):
    ok=pred==y
    z=dict(n=len(y),acc=ok.mean(),correct=int(ok.sum()))
    for key,bit in [('branch',8),('item',1),('alias',4),('wording',2)]:
        a=np.arange(len(y))
        b=a^bit
        sel=a<b
        n=int(sel.sum())
        z.update({key:(ok[sel]&ok[b[sel]]).mean(),key+'_correct':int((ok[sel]&ok[b[sel]]).sum()),key+'_n':n,key+'_change':(pred[sel]!=pred[b[sel]]).mean()})
    return z
def measures(x,ch,sl):
    pred=x['pred'][sl];y=x['gold'][sl]
    rates0=rates(pred,y)
    s=x['score'][sl].copy()
    t=x['target'][sl]
    row=x['records'][sl]
    b=x['branchpos'][sl]
    i=x['objpos'][sl]
    p=x['ptrue'][sl].astype(float)
    ix=np.arange(len(y))
    assert np.all(y==row[ix,t]) and p.min()>0
    u=ix^8;v=ix^1
    assert (row==row[u]).all() and (row==row[v]).all()
    assert np.isfinite(s).all() and np.isfinite(p).all()
    rates0.update(nll=-np.log(p).mean(),pcorrect=p.mean(),table_count=len(np.unique(x['table'][sl])))
    if (np.diff(np.sort(row),axis=1)!=0).all():
        rates0['evidence']=(s[:,3].argmax(1)==t).mean()
    if ch not in ('B','BD','B4','I','I4','IU','IR','IK','IKshift','IQ'):
        assert (y!=y[u]).all() and (y!=y[v]).all()
        sm=s[:,2]
        sn=s[:,3]
        first=(b==b[:,:1])
        # Always retain the group of the first literal record in case of a tie.
        assert (first.sum(1)==2).all()
        gs=first==(sm[first].reshape(-1,2).sum(1)>=sm[~first].reshape(-1,2).sum(1))[:,None]
        top=np.argsort(-sm,axis=1,kind='stable')[:,:2]
        flat=np.zeros_like(gs)
        flat[ix[:,None],top]=True
        def choose(mask):
            return np.where(mask,sn,-np.inf).argmax(1)==t
        same_b=b==b[ix,t,None]
        same_i=i==i[ix,t,None]
        g,h=choose(gs),choose(flat)
        arg=sn.argmax(1)
        rates0.update(G=g.mean(),F=h.mean(),saved=int((g&~h).sum()),lost=int((~g&h).sum()),kept=gs[ix,t].mean(),flat_kept=flat[ix,t].mean(),ideal=choose(same_b).mean(),ideal_item=choose(same_i).mean(),single_G=(g&~(pred==y)).mean(),right_wrong=((arg==t)&(pred!=y)).mean(),wrong_right=((arg!=t)&(pred==y)).mean(),both=((arg==t)&(pred==y)).mean(),
            wrong_b=(pred==y[u]).mean(),wrong_i=(pred==y[v]).mean(),wrong_bi=(pred==y[u^1]).mean(),outside=(pred[:,None]!=row).all(-1).mean())
        rates0.update(same_mask=(gs==flat).all(1).mean(),same_pick=(np.where(gs,sn,-np.inf).argmax(1)==np.where(flat,sn,-np.inf).argmax(1)).mean(),
                      G_keep_lost=(~gs[ix,t]&flat[ix,t]).sum(),G_keep_saved=(gs[ix,t]&~flat[ix,t]).sum(),
                      within_B=((sn[ix,t]>sn[ix,t[v]])+.5*(sn[ix,t]==sn[ix,t[v]])).mean(),
                      within_I=((sn[ix,t]>sn[ix,t[u]])+.5*(sn[ix,t]==sn[ix,t[u]])).mean())
        for a,m in [('B',same_b),('I',same_i)]:
            contrast=(s*m[:,None,:]).sum(2)/2-(s*(~m)[:,None,:]).sum(2)/2
            for j in range(4):
                rates0[a+str(j+1)]=((contrast[:,j]>0)+.5*(contrast[:,j]==0)).mean()
                rates0[a+'_gap'+str(j+1)]=contrast[:,j].mean()
                rates0['row'+str(j+1)]=(s[:,j].argmax(1)==t).mean()
        assert abs(rates0['G']-rates0['F']-(rates0['saved']-rates0['lost'])/len(y))<1e-9
        assert abs(sum(rates0[k] for k in ('acc','wrong_b','wrong_i','wrong_bi','outside'))-1)<1e-7
    return rates0
def bench(src,stage,dst,exp='e11'):
    cert=verified(src)
    basic=[];curves=[];fits=[];short=[]
    for w in sorted((src/stage).iterdir()):
        if not w.is_dir():continue
        arms=sorted(p for p in w.iterdir() if p.is_dir())
        initial={}
        for arm in arms:
            ck=load(arm/'done.json')
            initial[arm.name]=ck['initial']
            trace=pd.read_csv(arm/'updates.csv')
            assert len(trace)==ck['end'] and (trace.step*64==trace.valid_tokens).all()
            assert np.isfinite(trace[['ce','grad_norm','lr']]).all().all()
            fits.append(dict(stage=stage,world=int(w.name),arm=arm.name,seconds=ck['elapsed'],updates=ck['end'],answers=ck['tokens'],parameters=ck['parameters'],final_train_batch_ce=ck['last_ce'],mean100=trace.ce[-100:].mean(),mean_norm=trace.grad_norm.mean(),clip=(trace.grad_norm>1).mean(),init=ck['initial'],final=ck['final']))
            curve=pd.read_csv(arm/'curve.csv')
            curve['stage']=stage;curve['world']=int(w.name);curve['arm']=arm.name
            curves.append(curve)
        if exp=='e11':
            assert len({v for k,v in initial.items() if k!='D'})==1
        for panel,k in itertools.product(['regular','rare'],[1024,8192]):
            file=panel+'_'+str(k)+'.npz'
            primary=['J','B','B4','I','I4'] if exp=='e11' else (['J','P','C','Zero'] if exp=='e12' else ['J','Rec','Ask','Both','Late','Filler','Novel'])
            if exp=='e14':primary=['J','JU','JK','JS','JV','Zero','ZU','ZK']
            if exp=='e15':primary=['J','Rec','Pad','Row','ZeroRec','ZeroRow']
            ids=[set(np.load(a/file)['table']) for a in arms if a.name in primary]
            assert len(ids)==len(primary)
            joint=np.array(sorted(set.intersection(*ids)))
            assert len(joint)>=10
            for arm in arms:
                prev=load(arm/f'result_{k}.json')
                with np.load(arm/file) as x:
                    tbl=x['table']
                    assert (tbl.reshape(-1,16)==tbl[::16,None]).all()
                    for matched,sel in [('full',slice(None)),('matched',np.isin(tbl,joint))]:
                        if matched=='matched' and arm.name not in primary:continue
                        fresh=measures(x,arm.name,sel)
                        if matched=='full':
                            for key,val in prev[panel].items():
                                assert key in fresh and abs(val-fresh[key])<1e-5,(arm,k,panel,key,val,fresh.get(key))
                        base=dict(stage=stage,world=int(w.name),arm=arm.name,panel=panel,step=k,subset=matched,fit=prev['train']['acc'],train_n=prev['train']['n'])
                        basic.append(dict(base,**fresh))
        print('verified',stage,w.name,len(arms),flush=True)
    a=store(dst,'raw',basic)
    store(dst,'training',fits)
    store(dst,'curve',pd.concat(curves))
    u=a[(a.subset=='full')&(a.step==8192)]
    z=u.groupby(['arm','panel']).mean(numeric_only=True).reset_index()
    store(dst,'long',z)
    print(z[['arm','panel','acc','branch','item','evidence','G','F','ideal','ideal_item']].round(4).to_string(index=False))
    return a
def e11_stats(dst,x):
    x=x[(x.step==8192)&(x.subset=='full')]
    def panel(arm,label='regular'):
        return x[(x.arm==arm)&(x.panel==label)].set_index('world').sort_index()
    b=panel('B4');i=panel('I4');j=panel('J');r=panel('J','rare')
    criteria=lambda p,k:(p.acc>=.7)&(p[k]>=.5)
    u=criteria(b,'branch');v=criteria(i,'item')
    gate=(j.acc>=.7)&(j.evidence>=.5)&(r.branch>=.5)
    n=len(b)
    gapb=100*(b.branch-j.branch);gapi=100*(i['item']-j['item'])
    h1=dict(b_pass=int(u.sum()),i_pass=int(v.sum()),both=int((v&u).sum()),Jpass=int(gate.sum()),B_gap=bootstrap(gapb,121608),I_gap=bootstrap(gapi,121608))
    h1['support']=n==12 and min(h1['b_pass'],h1['i_pass'])>=10 and max(gapb.mean(),gapi.mean())>=10
    h3=effect(100*(r.G-r.F),121608,5)
    h3.update(baseline=int(gate.sum()),support=h3['positive'] and int(gate.sum())>=10,ceiling=100*(1-r.F.mean()),saved=int(r.saved.sum()),lost=int(r.lost.sum()),kept_G=r.kept.mean(),kept_F=r.flat_kept.mean(),direct=r.evidence.mean(),nquery=int(r.n.sum()))
    store(dst,'gates',pd.DataFrame(dict(world=j.index,B_pass=u,I_pass=v,J_pass=gate,reg=j.acc,reg_evidence=j.evidence,rare_B=r.branch,G=r.G,F=r.F,G_minus_F=100*(r.G-r.F))).reset_index(drop=True))
    immutable(dst/'freeze_scores.json',dict(H1=h1,H3=h3))
if __name__=='__main__':
    exp,stage,at=sys.argv[1:]
    dst=OUT/f'{exp}_{stage}_{at}'
    dst.mkdir(parents=True,exist_ok=True)
    x=bench(ROOT/exp/stage/at,stage,dst,exp)
    if exp=='e11':e11_stats(dst,x)
