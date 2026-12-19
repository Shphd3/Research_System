"""Prespecified secondary paired tests. Native predictions separate from attention ranks."""
from common import *
from readout import POS,all_scores,fourth_cache,last_logits,prefix_masks
def integer(x,dev):
    return torch.as_tensor(x,device=dev,dtype=torch.long)
@torch.no_grad()
def paths(m,ev,seed,dev,loc,mu,quick=False):
    m.eval()
    rows=[]
    check={'restore_logit_error':0.,'replay_logit_error':0.,'q_score_error':0.,'token_leak_error':0.}
    for label in ['regular','rare']:
        n=64 if quick else len(ev[label]['x'])
        data={k:integer(v[:n],dev) for k,v in ev[label].items()}
        scores=[];rd=[];gold=[];orig=[];preds=[];priors=[];saved=[]
        for offset in range(0,n,256):
            d={k:v[offset:offset+256] for k,v in data.items()}
            x=d['x']
            y=d['y']
            b=d['branch']
            target=d['target']
            ix=torch.arange(len(y),device=dev)
            v,states=m(x,True)
            s=all_scores(m,states)
            ca=fourth_cache(m,states)
            nat=ca[-1]
            r,replay=last_logits(m,ca)
            dft=mu[b^1,2]-mu[b,2]
            back=states[3].clone()
            back[:,-1]=(back[:,-1]+dft)-dft
            back=m.head(m.ln_o(m.layers()[3](back,m.causal)[:,-1]))
            for attr,error in [('restore_logit_error',v-back),('replay_logit_error',v-replay[:,0])]:
                check[attr]=max(check[attr],float(error.abs().max()))
                assert check[attr]<1e-4,check
            original=v.argmax(1)
            orig.append(original);gold.append(y)
            # Row-wise 00 / 11 come directly from the native logits.
            # 10 with the paired index reversed yields 01 because the change is an involution.
            ans={}
            for bit,key in ((8,'branch'),(1,'item'),(4,'alias')):
                alt=ix^bit
                assert ((x!=x[alt]).sum(-1)==1).all()
                assert ((y==y[alt])==(bit==4)).all()
                for t in range(1,4):
                    h=states[t]
                    val=float((h[:,:33]-h[alt,:33]).abs().max())
                    check['token_leak_error']=max(check['token_leak_error'],val)
                    assert val<1e-5
                    w=h.clone()
                    w[:,-1]=h[alt,-1]
                    for block in m.layers()[t:]:
                        w=block(w,m.causal)
                    u=m.head(m.ln_o(w[:,-1]))
                    ans[(key,'end'+str(t))]=(u,bit)
                    ans[(key,'prefix'+str(t))]=(u[alt],bit)
                qscore,qout=last_logits(m,ca,q=nat[alt,None])
                err=float((qscore[:,0]-s[3][alt]).abs().max())
                check['q_score_error']=max(check['q_score_error'],err)
                assert err<1e-4
                ans[(key,'q4')]=(qout[:,0],bit)
                ans[(key,'noq4')]=(qout[alt,0],bit)
                ans[(key,'native')]=(v[alt],bit)
                ans[(key,'unchanged')]=(v,bit)
            marks=prefix_masks(x,s[2])
            B=x[:,2:33:8]
            I=x[:,4:33:8]
            same={k:a==a[ix,target][:,None] for k,a in [('B',B),('I',I)]}
            for k,mask in [('G',marks['G']),('F',marks['F']),*same.items()]:
                assert (mask.sum(1)==2).all()
                _,nv=last_logits(m,ca,mask=mask)
                ans[('mask',k)]=(nv[:,0],0)
            ans[('mask','native')]=(v,0)
            cu=[]
            for (k,name),(value,bit) in ans.items():
                a=ix^bit
                pred=value.argmax(1)
                both=(original==y)&(original[a]==y[a])
                ny=y[a]
                cu.append(torch.stack([(pred==ny).float(),(pred==y).float(),(pred==original).float(),
                    both.float(),((pred==ny)&both).float(),value[ix,ny]-value[ix,y],value.softmax(-1)[ix,ny]],1))
            scores.append(torch.stack(cu,1))
            preds.append(torch.stack([v[0].argmax(1) for v in ans.values()],1))
            # Last position and code positions, scored with the same vocabulary head.
            # This is a diagnostic before round four, not supervision or a native early exit.
            read=[]
            for j in range(4):
                def group(z):
                    return (torch.where(z,s[j],0).sum(1)>torch.where(~z,s[j],0).sum(1)).float()+0.5*(torch.where(z,s[j],0).sum(1)==torch.where(~z,s[j],0).sum(1)).float()
                lp=m.head(m.ln_o(states[j+1][:,-1]))
                read.append(torch.stack([group(same['B']),group(same['I']),(s[j].argmax(1)==target).float(),
                    (lp.argmax(1)==y).float(),lp.softmax(-1)[ix,y]],1))
            rd.append(torch.stack(read,1))
            # Only final native scores, in all 71 classes, for exact example verification.
            saved.append(v)
        a=torch.cat(scores).cpu().numpy()
        d=torch.cat(rd).cpu().numpy()
        assert np.isfinite(a).all() and np.isfinite(d).all()
        fields=['dest','source','kept','original_both','converted','logit_diff','p_new']
        for j,(key,tag) in enumerate(ans.keys()):
            avg=a[:,j].astype(float).mean(0)
            rows.append(dict(seed=seed,panel=label,axis=key,part=tag,n=n,**dict(zip(fields,avg.tolist())),ndual=int(a[:,j,3].sum()),nconv=int(a[:,j,4].sum())))
        np.savez_compressed(loc/f'paths_{label}.npz',axis=np.array([k for k,v in ans]),part=np.array([v for k,v in ans]),fields=fields,
            metrics=a,readout=d,read_names=['branch','item','row','head','p'],pred=torch.cat(preds).cpu().numpy().astype('i2'),
            gold=torch.cat(gold).cpu().numpy().astype('i2'),original=torch.cat(orig).cpu().numpy().astype('i2'),native_logits=torch.cat(saved).cpu().numpy(),
            table=ev[label]['table'][:n])
    csvfile(loc/'paths.csv',rows)
    write(loc/'paths.json',check)
    print('PATHS',seed,check,flush=True)
