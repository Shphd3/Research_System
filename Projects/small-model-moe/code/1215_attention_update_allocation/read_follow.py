"""Reductions of the extra real-data checks. Each substage must first produce its own DONE marker."""
from read_real import *
from scipy.stats import spearmanr
from read_pc import decode,boot
def read_p2(folder):
    d=ROOT/folder
    records=[np.load(d/f'swap{i}.npz') for i in range(4)]
    idx=np.concatenate([v['idx'] for v in records])
    a=np.concatenate([v['data']for v in records])
    z=np.concatenate([v['z']for v in records])
    h=np.load(ROOT/'inputs/pc2_probe.npz')
    flags=h['flags']
    counts=h['counts']
    ids=h['ids'][idx]
    assert np.array_equal(idx,np.arange(0,1024,4)) and a.shape==(256,4,63,18,4)
    print('correlations',np.corrcoef(z.flatten(),h['z'][idx].flatten())[0,1])
    tok=ids[:,:,:-1]
    other=ids[:,:,1:]
    ws=flags[tok,2]
    enough=counts[tok]>=16
    latin=flags[tok,0]
    following=flags[other,1]
    saved=[]
    for pc in [0,1]:
        s=z[:,:,:63,pc]
        strong=np.abs(s)>=2
        groups={'all':s==s,'ws':ws,'nonws':~ws,'enough':enough,'new_line':flags[tok,3],
              'strong':strong,'strong_ws':strong&ws,'strong_ws_enough':strong&ws&enough,
              'strong_nonws':strong&~ws,'strong_supported':strong&enough,
              'strong_nonws_enough':strong&~ws&enough,'strong_alpha':strong&latin,
              'strong_next':strong&latin&following,'strong_no_next':strong&latin&~following}
        k=2+8*pc
        orig=a[:,:,:,0,0]
        drop=a[:,:,:,k,0]-orig
        mu=a[:,:,:,k+1,0]-orig
        flip=a[:,:,:,k+2,0]-orig
        rnd=a[:,:,:,k+3:k+7,0].mean(-1)-orig
        bf=a[:,:,:,k+7,0]-a[:,:,:,1,0]
        for name,q in groups.items():
            if not q.any():continue
            sel=q.reshape(len(q),-1)
            closure=lambda x:boot(x.reshape(len(q),-1),sel)
            lc,el,eh=closure(drop-rnd)
            dc,dl,dh=closure(drop)
            cm,ml,mh=closure(mu)
            row=dict(pc=pc+1,group=name,n=int(q.sum()),packs=int(sel.any(1).sum()),origin=float(orig[q].mean()),
                     drop=dc,lo=dl,hi=dh,conditional=cm,c_lo=ml,c_hi=mh,reflected=float(flip[q].mean()),
                     random=float(rnd[q].mean()),net=lc,net_lo=el,net_hi=eh,
                     bf16_drop=float(bf[q].mean()),mean_palpha=float(a[:,:,:,0,1][q].mean()),
                     delta_palpha=float((a[:,:,:,k,1]-a[:,:,:,0,1])[q].mean()))
            saved.append(row)
            if name in ('all','strong_ws_enough','strong_nonws_enough','strong_alpha','strong_next'):
                print(pc+1,name,row['n'],np.round([row[k0]for k0 in ['drop','conditional','random','bf16_drop','delta_palpha']],6))
    write(OUT/'pc_verify.csv',saved)
    e=np.load(d/'examples.npz')
    ex=[]
    for i,doc in enumerate(e['doc']):
        j=e['pos'][i]
        ids=e['ids'][i]
        p=e['data'][i]
        pc=1 if int(doc) in (72361,17997,42369,22065) else 2
        qs=[0,2+8*(pc-1),3+8*(pc-1)]
        x=dict(doc=int(doc),pos=int(j),pc=pc,z=float(e['z'][i,pc-1]),prefix=decode(ids[max(j-10,0):j]),
               current=decode(ids[j]),next=decode(ids[j+1]),remaining=decode(ids[j+2:j+7]))
        for mode,ix in zip(['start','remove','conditional'],qs):
            x[mode+'_p']=float(np.exp(-p[ix,0]))
            x[mode+'_letters']=float(p[ix,1])
            x[mode+'_argmax']=decode(p[ix,2])
        ex.append(x)
        print(doc,pc,repr(x['current']),repr(x['next']),np.round([x[k+'_p']for k in ('start','remove','conditional')],5),
              np.round([x[k+'_letters'] for k in ('start','remove','conditional')],4))
    write(OUT/'pc_examples.csv',ex)

def controls(folder):
    base=ROOT/folder
    series=[];scales=[]
    for b in 'qkvo':
        prof=np.load(base/f'center_{b}.npz')
        inds={k:set((-prof[k]).argsort(kind='stable')[:8])for k in ['F','E','FC','EC','unit','std','F_no_space','E_no_space']}
        vals={f'rho_{x}_{y}':corr(prof[x],prof[y]) for x,y in [('F','E'),('FC','EC'),('unit','E'),('std','E'),('F','EC'),('F_no_space','E_no_space')]}
        vals.update({f'overlap_{x}_{y}':len(inds[x]&inds[y]) for x,y in [('F','E'),('F','FC'),('FC','EC'),('E','EC'),('F','unit'),('F','F_no_space'),('E','E_no_space')]})
        scales.append(dict(block=b,n=int(prof['n']),n_nows=int(prof['nonws']),**vals))
        print('scale',b,np.round(list(vals.values()),3))
        for r in range(4):
            a,c=[read(base/f'sham_{b}_{r}_{i}.json')for i in (0,1)]
            for arm in a:
                x,y=[np.array([np.mean(t['nll'])for t in u[arm]['vals']])for u in (a,c)]
                assert x[0]==y[0]==y[1]
                for j in range(5):
                    gain0=x[0]-x[1]
                    series.append(dict(block=b,arm=arm,seed=r,later_steps=j,initial=x[0],with_write=x[j+1],
                       sham=y[j+1],net=y[j+1]-x[j+1],write_gain=gain0,total_gain=x[0]-x[j+1],
                       common_only=x[0]-y[j+1],norm=a[arm]['norms'][j],err=a[arm].get('replay_max_abs',None)))
    write(OUT/'scale_checks.csv',scales)
    write(OUT/'sham_detail.csv',series)
    stats=[]
    for b in 'qkvo':
        for arm in ('dense','dense_match','a0','a1','equal'):
            for j in range(5):
                rows=[x for x in series if x['arm']==arm and x['block']==b and x['later_steps']==j]
                avg={k:np.mean([r[k]for r in rows]) for k in ['initial','with_write','sham','net','write_gain','total_gain','common_only','norm']}
                avg['ratio']=avg['net']/avg['write_gain']if abs(avg['write_gain'])>=.001 else None
                stats.append(dict(block=b,arm=arm,later_steps=j,**avg))
                if j==4:print('sham',b,arm,np.round([avg[k]for k in ('write_gain','total_gain','common_only','net','ratio')],6))
    write(OUT/'sham.csv',stats)

def transport(folder):
    base=ROOT/folder
    obs=[];fit=[];streams=[]
    for b in 'qkvo':
        meta=read(base/f'questions_{b}.json')
        fd=read(base/f'finite_{b}.json')
        for d in DEFS:
            z=np.load(base/f'{b}_{d}.npz')
            net=z['alt_high'].astype(float)
            assert net.shape==(80,192,3)
            def source(k,key='stratum'):
                return np.array([x[key]for x in meta[k]])
            same=source('write')[:,None]==source('write')[None,:]
            same_group=source('write','group')[:,None]==source('write','group')[None,:]
            eyes=np.eye(80,dtype=bool)
            panels={'self':z['write_write'][eyes],'reverse':z['alt_write'][eyes],
                    'same_context_other_question':z['write_write'][same_group&~eyes],
                    'swapped':z['cf_write'][eyes],'same_relation_new':z['alt_write'][same&~same_group],
                    'other_relation':z['alt_write'][~same],'hot':net.reshape(-1,3)}
            for k,a in panels.items():
                A,P,C=a.T.astype(float)
                denom=(A@A)
                scale=(A@P)/denom
                residual=np.linalg.norm(P-scale*A)/np.linalg.norm(P)
                obs.append(dict(block=b,definition=d,panel=k,entries=len(A),A=A.mean(),P=P.mean(),C=C.mean(),scalar=scale,
                     relative_residual=residual,A_help=np.mean(A>0),P_help=np.mean(P>0),
                     retain_positive=P[A>0].sum()/A[A>0].sum()if (A>0).any()else None,
                     retain_negative=P[A<0].sum()/A[A<0].sum()if (A<0).any()else None))
            # Average two questions per passage pair before computing noise.
            colors=source('high').reshape(-1,2)
            assert np.array_equal(colors[:,0],colors[:,1])
            groups=net.reshape(80,96,2,3).mean(2)
            assert all(np.sum(colors[:,0]==v)==24 for v in set(colors[:,0]))
            mu=groups.mean(1)
            within=sum(groups[:,colors[:,0]==v].var(axis=1)for v in set(colors[:,0]))/16
            random=groups.var(1)/4
            for i,t in enumerate(['shared','expert','centered']):
                sign=float(mu[:,i].mean())
                rms=float(np.mean(mu[:,i]**2)**.5)
                noise=float(within[:,i].mean()**.5)
                signal=float(panels['reverse'][:,i].mean())
                streams.append(dict(block=b,definition=d,path=t,mean=sign,rms_means=rms,noise=noise,
                                    random_noise=float(random[:,i].mean()**.5),reversal=signal,ratio=signal/noise,
                                    target_n=80,paired_groups=96))
            for k,v in fd[d].items():
                for i,t in enumerate(('shared','expert')):
                    for step in v[t]:
                        fit.append(dict(block=b,definition=d,receiver=k,path=t,predicted=v['predicted'][i],**step))
    write(OUT/'transport.csv',obs);write(OUT/'noise.csv',streams);write(OUT/'finite.csv',fit)
    for b in 'qkvo':
        for d in ['F','T']:
            pair=[x for x in streams if x['block']==b and x['definition']==d]
            A,P=pair[:2]
            print(b,d,'rev/noise change',np.round([A['reversal'],P['reversal'],A['noise'],P['noise'],
                P['ratio']/A['ratio'],A['mean'],P['mean']],5))
    selected=[x for x in fit if x['eta']==.0016]
    print('finite',len(selected),sum(x['predicted']*x['gain']>0 for x in selected))
if __name__=='__main__':
    for func,folder in [(read_p2,'pcverify-r3'),(transport,'transfer-r3'),(controls,'checkreal-r3')]:
        if (ROOT/folder/'DONE').is_file():func(folder)
