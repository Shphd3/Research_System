"""Can keys transport the address while values transport the content?
Only id-derived full input variants contribute second-read keys and values.
"""
from common import *
from readout import POS
from data import table_keys
from e11_rounds import permute_codes,transfer
AXES=dict(branch=8,item=1)
def addr(x,key):
    j=torch.as_tensor(POS,device=x.device)-(5 if key=='branch' else 3)
    src=x[:,j];other=src.min(1).values[:,None]+src.max(1).values[:,None]-src
    assert ((src!=other).all() and torch.equal(src.sort(1).values,other.sort(1).values))
    y=x.clone();y[:,j]=other
    assert ((y!=x).sum(1)==4).all()
    return y
def verify(x,y,ix,targets):
    code=torch.as_tensor(POS,device=x.device)
    b=x[ix,code[targets]-5];i=x[ix,code[targets]-3]
    match=(y[:,code-5]==b[:,None])&(y[:,code-3]==i[:,None])
    assert (match.sum(-1)==1).all() and torch.equal(x[:,33:],y[:,33:])
    return y[:,code][match]
def start(m,h,key,value):
    # Only the last query matters here. Other updated positions are dropped.
    layer=list(m.layers())[1]
    u=layer.ln_a(key);v=layer.ln_a(value)
    q=layer.w_q(u).unsqueeze(1)
    k=layer.w_k(u).unsqueeze(1)
    v=layer.w_v(v).unsqueeze(1)
    a=F.scaled_dot_product_attention(q,k,v,attn_mask=m.mask_at(1)).squeeze(1)
    y=h[1]+layer.w_o(a)
    y=(y+layer.w_2(F.gelu(layer.w_1(layer.ln_m(y)))))[:,-1:]
    for j,layer in enumerate(m.layers()):
        if j<2:continue
        y=layer(torch.cat((h[j][:,:-1],y),1),m.mask_at(j))[:,-1:]
    return m.head(m.ln_o(y[:,0]))
@torch.no_grad()
def cross(m,ev,tr,seed,dev,loc,quick=False):
    d=ev['rare']
    n=64 if quick else len(d['x'])
    seen=set(table_keys(tr))
    a={k:torch.as_tensor(d[k][:n],device=dev,dtype=torch.long) for k in ['x','y','target']}
    saved={};errors=[];single_mismatch=0;compared=0
    comparisons=dict(np.load(loc/'rounds.npz'))
    for f in range(0,n,256):
        sl=slice(f,min(f+256,n));x,gold,tgt=(a[k][sl] for k in ['x','y','target'])
        ix=torch.arange(len(x),device=dev)
        assert len(x)%16==0
        scores,h=m(x,True)
        s=h[1];bank={};texts={}
        def pred(name,p):
            assert torch.isfinite(p).all()
            raw=p.argmax(-1).cpu().numpy().astype('i2')
            saved.setdefault(name,[]).append(raw)
            return raw
        pred('native',scores)
        base=start(m,h,s,s)
        err=(base-scores).abs().max().item()
        assert err<1e-4 and torch.equal(base.argmax(-1),scores.argmax(-1)),(err,seed,f)
        errors.append(err)
        def donor(label,y,bit,fork=True):
            nonlocal single_mismatch,compared
            assert torch.equal(verify(x,y,ix,tgt),gold[ix^bit])
            match=np.array([k in seen for k in table_keys({'x':y[::16].cpu().numpy()})]).repeat(16)
            saved.setdefault('overlap_'+label,[]).append(match)
            out,p=m(y,True)
            pred('natural_'+label,out)
            if fork:
                texts[label]=y
                temp=s.clone()
                temp[:,POS]=p[1][:,POS]
                assert torch.equal(temp[:,-1],s[:,-1])
                bank[label]=temp
                for mode,z,j in [('K',start(m,h,temp,s),21),('V',start(m,h,s,temp),17)]:
                    px=pred(mode+'_'+label,z)
                    if label.startswith('code'):
                        prior=comparisons[label+'_pred'][sl,j]
                        single=np.count_nonzero(prior!=px)
                        single_mismatch+=int(single);compared+=len(px)
                        assert single==0,(label,mode,seed,single)
        for axis,b in AXES.items():
            donor('addr_'+axis,addr(x,axis),b)
            donor('code_'+axis,permute_codes(x,b),b)
        for i,b1 in AXES.items():
            for j,b2 in AXES.items():
                y=texts['addr_'+i].clone();y[:,POS]=texts['code_'+j][:,POS]
                key=i+'_'+j
                donor(key,y,b1^b2,False)
                pred('double_'+key,start(m,h,bank['addr_'+i],bank['code_'+j]))
    pack={name:np.concatenate(chunks) for name,chunks in saved.items()}
    pack.update(gold=d['y'][:n],table=d['table'][:n],records=d['x'][:n,POS])
    assert np.array_equal(pack['native'],comparisons['item_old'])
    assert compared==4*n and single_mismatch==0
    np.savez_compressed(loc/'crossed.npz',**pack)
    write(loc/'crossed.json',dict(seed=seed,n=n,checks=len(errors),max_error=max(errors),changed=0,singles=compared,single_mismatch=single_mismatch))
    print('CROSSED',seed,n,'base error',max(errors),'native + control replays verified',flush=True)
if __name__=='__main__':
    from e13 import inputs,raw,factory
    assert sys.argv[1]=='smoke'
    src=ROOT/'local-engineering/sm13a/smoke/82100/Both'
    dst=Path(os.environ['OUT']);dst.mkdir(parents=True)
    a=raw(82100,'dev');tr,ev,_=inputs(a,'Both',82100)
    m=factory(82100,'Both')
    m.load_state_dict(torch.load(src/'s8.pt',map_location='cpu',weights_only=False)['model'])
    m.eval();torch.set_num_threads(2)
    transfer(m,ev,tr,82100,'cpu',dst,True)
    cross(m,ev,tr,82100,'cpu',dst,True)
