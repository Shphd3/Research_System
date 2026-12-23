from statcommon import *
def main():
    bins=[];ext=[];per=[];bind=[];items=[]; checks=[];turns=[]
    bc=readset('binding')
    for a,s in allpoints():
        tag=dict(model=a,step=s,tokens=s*130944)
        q=p0path(a,s,'real')
        if q.exists():
            z=np.load(q)
            h=(z['lp'][:,0]-z['lp'][:,1]).reshape(4,64,2).mean(-1)
            for b,u in [('both',h),('high_school',h[:2]),('college',h[2:])]:
                ext.append({**tag,'panel':b,**stats(hit(u),len(u),len(STE[a])),'correct':hit(u).sum(),'margin':u.mean(),'min_rate':hit(u).mean(-1).min()})
        q=p0path(a,s,'binding')
        if q.exists():
            z=np.load(q)
            assert all(v['fam']==r and v['task']==t for v,r,t in zip(bc,z['fam'],z['g']))
            m=(z['lp'][:,0]-z['lp'][:,1]).reshape(16,4,2,2,2,2,4)
            for k,name in enumerate(['copy','box','direct','bind']):
                h=m[...,k]
                hitv=hit(h)
                g=hitv.reshape(16,-1).mean(1)
                if k==1:
                    xswap=joint=np.nan
                else:
                    xswap=(h.min(axis=2)>0).mean()
                    joint=(h.min(axis=(2,3))>0).mean()
                yswap=(h.min(axis=3)>0).mean()
                obj=dict(**tag,task=name,n_calls=h.size,correct=hitv.sum(),n_pairs=h.size//2,both_owner=xswap,both_color=yswap,joint4=joint,
                    follows_owner=hit(h.mean(2)).mean() if k!=1 else np.nan,follows_color=hit(h.mean(3)).mean(),avg_margin=h.mean(),
                    **stats(g,1,len(STE[a])))
                bind.append(obj)
        for mode in ('plain','shuffle','nocue','code','blank'):
            q=p0path(a,s,m=mode)
            if not q.exists():continue
            z=panel(q);mm=margin(z)
            train=p0path(a,s,m=mode,fold='fit')
            fit=margin(panel(train)) if train.exists() else None
            raw=(z['lp'][:,0]-z['lp'][:,1]).reshape(8,32,2,3,-1)
            for t in range(3):
                m=mm[:,:,:,t]
                oth=pair(m,t)
                rawg=raw[:,:,:,t]
                calibrated=m-fit_offset(fit[...,t],t) if fit is not None else None
                sign=signed(t)
                for style,ix in [('A',[0]),('B',[1]),('avg',[0,1])]:
                    y=hit(m[:,:,ix]).mean(-1);py=oth[:,:,ix].mean(-1)
                    row={**tag,'mode':mode,'level':t+1,'style':style,'correct':y.sum(),**stats(y,8,len(STE[a])),**groupci(y),
                        'margin':m[:,:,ix].mean(),'both_styles_correct':(m.min(-1)>0).mean(),
                        'first_option':hit(rawg[:,:,ix,0]).mean(),'other_order':hit(rawg[:,:,ix,-1]).mean(),
                        'agree_order':(np.sign(rawg[:,:,ix,0])==np.sign(rawg[:,:,ix,-1])).mean(),
                        'left':y[sign>0].mean(),'right':y[sign<0].mean(),'min_leaf':y.mean(1).min(),
                        'pair_'+ 'n':py.size,**{'pair_'+k:v for k,v in stats(py,4,len(STE[a])).items() if k!='n'}}
                    if calibrated is not None:
                        c=hit(calibrated[:,:,ix]).mean(-1)
                        row.update({'cal_'+k:v for k,v in stats(c,8,len(STE[a])).items() if k!='n'})
                    bins.append(row)
                for idx in range(1<<t):
                    sl=slice(idx*(8>>t),(idx+1)*(8>>t));nt=8>>t
                    v=m[sl];d=hit(v);l,h=np.split(d,2)
                    j={**tag,'mode':mode,'level':t+1,'node':idx,'left':l.mean(),'right':h.mean(),'A':d[...,0].mean(),'B':d[...,1].mean(),
                       'Al':stats(d[...,0],nt)['l95'],'Bl':stats(d[...,1],nt)['l95'], 'both':(v.min(-1)>0).mean(),**stats(d.mean(-1),nt),
                       'pair':hit(v[:nt//2]+v[nt//2:]).mean(),'scale_left':v[:nt//2].mean(),'scale_right':v[nt//2:].mean()}
                    if fit is not None:j['cal']=hit(calibrated[sl]).mean()
                    per.append(j)
            checks.append({**tag,'mode':mode,'sham':max(z['errs']),'n_cases':len(z['lp'])})
    for name,rr in [('p0_semantics.csv',bins),('p0_nodes.csv',per),('p0_real.csv',ext),('p0_binding.csv',bind),('p0_qa.csv',checks)]:
        if rr:writecsv(name,rr)
    print('Main task model step level A B criterion pair calibrated',flush=True)
    for e in bins:
        if e['style']!='avg' or e['mode']!='plain':continue
        v=[b for b in bins if (b['model'],b['step'],b['level'],b['mode'])==(e['model'],e['step'],e['level'],e['mode']) and b['style']!='avg']
        if e['model'] in ('base','full'):print(e['model'],e['step'],e['level'],*(round(b['mean']*100,1) for b in v),all(b['l95']>.5 for b in v),round(e['pair_mean']*100,1),round(e.get('cal_mean',0)*100,1))
if __name__=='__main__':main()
