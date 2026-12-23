"""S9. E21's L6 crossed swaps and change of raw V, same web items."""
from runner21 import *
from statcommon import stats,writecsv
def fname(s):return J/f'webmix_{s}.npz'
@torch.no_grad()
def score(s):
    assert s in (3000,6000)
    if fname(s).is_file():return
    assert path('full',s,'questions').exists() and (J/f'web_{s}.npz').is_file()
    src=J.parent/'1223_write_mechanism/fresh.npz'
    assert sha(src)==json.load(open(G/'web_assets.json'))['assets'][-1]['identity']['file_sha256']
    init();n,f=load('full',s)
    ids=np.load(src)['ids'];assert ids.shape==(256,129)
    old=np.load(J/f'web_{s}.npz')
    out=collections.defaultdict(list);proof=[]
    for i in range(0,256,32):
        u=gpu(ids[i:i+32]);inp=u[:,:128];p=Replay(n,inp)
        assert p.mem[4][0].shape[-1]==128
        if i==0:
            assert (p.true-f(n,inp)).abs().max()<1.e-4
            assert torch.equal(p.true,p.suffix({6:p.mem[6]}))
        def ll(h):
            z=n.head(n.nf(h[:,-32:])).log_softmax(-1)
            r=-z.gather(2,u[:,97:,None]).squeeze(-1);assert torch.isfinite(r).all()
            return r.cpu().numpy()
        truth=ll(p.true)
        k4,f4=p.mem[4];k5,f5=p.mem[5]
        d=p.g[5]*(p.v[5]-f4)
        add=f4+d;adj=f5-d;copy=f5+p.g[5]*(p.v[4]-p.v[5])
        wt=n.slot_gates[4](p.u[5]).unflatten(-1,(4,6)).softmax(-1).transpose(1,2)
        assert torch.equal(wt[...,-1:],p.g[5])
        by=sum(wt[...,j:j+1]*p.v[j] for j in range(5))
        for a,b in [(by+p.g[5]*p.v[4],copy),(by+p.g[5]*f4,adj),(add,(1-p.g[5])*f4+p.g[5]*p.v[5])]:
            assert (a-b).abs().max()<1.e-4
        out['native'].append(truth)
        out['gate'].append(p.g[5].squeeze(-1).cpu().numpy())
        proof.append(np.max(np.abs(truth-old['ref'][i:i+len(truth)])))
        for tag,a,b in [('44',k4,f4),('45',k4,f5),('54',k5,f4),('55',k5,f5),('5ins',k5,add),
                        ('5adj',k5,adj),('5old',k5,copy),('4old',k4,copy)]:
            s1=ll(p.suffix({6:(a,b)}));out[tag].append(s1)
            if tag in ('44','55'):
                expected=old['6_dn_firstKF' if tag=='44' else '6_dn_KF'][i:i+len(s1)]
                proof.append(np.abs((s1-truth)-expected).max())
    assert max(proof)<1.e-4
    save(fname(s),dict(**{k:np.concatenate(x) for k,x in out.items()},guard=np.array(proof)))
    print('Full',s,'raw complete. Max endpoint mismatch',max(proof),flush=True)
def summary():
    rows=[];per=[]
    for s in (3000,6000):
        if not fname(s).is_file():continue
        z=np.load(fname(s))
        a,b,c,d,e,f,j,k=[z[item].astype(float) for item in ['44','45','54','55','5ins','5adj','5old','4old']]
        values={'total':a-d,'K_first':a-c,'K_last':b-d,'F_first':a-b,'F_last':c-d,'K':(a-c+b-d)*.5,'F':(a-b+c-d)*.5,
                'FminusK':c-b,'cross':(c-d)-(a-b),'insert_first':c-e,'insert_last':f-d,'old_first':c-f,'old_last':e-d,
                'insert':(c-e+f-d)*.5,'reweight':(c-f+e-d)*.5,'insert_minus_reweight':f-e,'cross_F':f-d-c+e,
                'replace_by_V4_at_K5':j-d,'replace_by_V4_at_K4':k-b,'both_minus_native':d-z['native']}
        np.testing.assert_allclose(values['K']+values['F'],a-d)
        np.testing.assert_allclose(values['F']-values['K'],c-b)
        np.testing.assert_allclose(values['insert']+values['reweight'],c-d)
        np.testing.assert_allclose(values['insert']-values['reweight'],f-e)
        vals={k:v.mean(-1)for k,v in values.items()}
        vals['gate_mean']=z['gate'].astype(float).mean((1,2))
        for l,x in vals.items():
            r=dict(step=s,metric=l,positive=int((x>0).sum()),**stats(x,1))
            rows.append(r)
            if l in ['total','K','F','FminusK','F_last','insert','reweight','insert_minus_reweight','replace_by_V4_at_K5','replace_by_V4_at_K4']:
                print(s,l,*np.round([r[k]for k in ('mean','l95','h95')],6),r['positive'],flush=True)
        for i in range(256):
            per.append(dict(step=s,row=i,**{k:x[i] for k,x in vals.items()}))
    writecsv('web_mix.csv',rows);writecsv('web_mix_docs.csv',per)
if __name__=='__main__':
    if len(sys.argv)>1:score(int(sys.argv[1]))
    summary()
