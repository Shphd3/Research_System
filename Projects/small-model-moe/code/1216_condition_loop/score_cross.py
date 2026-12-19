"""Fixed hybrids with two donors, counted on all low-frequency questions."""
from measure import *
AXES=['branch','item']
AX=[(0,'original'),(8,'branch'),(1,'item'),(9,'diagonal')]
def summarize(src,w):
    path=src/'crossed.npz'
    meta=load(src/'crossed.json');n=meta['n']
    assert meta['max_error']<1e-4 and meta['singles']==4*n and not meta['single_mismatch'] and not meta['changed']
    q=dict(np.load(path))
    y=q['gold'];ix=np.arange(n)
    codes=np.column_stack([y[ix^b] for b,k in AX])
    assert (np.sort(codes,1)==np.sort(q['records'],1)).all()
    assert (np.diff(np.sort(codes,1),1)>0).all() and len(y)==n
    val=[];changes={}
    def add(name,kind,donor,axis,b):
        a=q[name]
        d=dict(world=w,n=n,mode=name,kind=kind,donor=donor,axis=axis,target=b,match=float((a==y[ix^b]).mean()))
        for j,key in AX:d[key]=float((a==y[ix^j]).mean())
        d['outside']=float((~(codes==a[:,None]).any(1)).mean())
        assert np.isclose(sum(d[k] for j,k in AX)+d['outside'],1.)
        d['overlap']=int(q['overlap_'+name[8:]].sum()) if name.startswith('natural_') else 0
        val.append(d)
        return d['match']
    native=add('native','original','none','none',0)
    gates=[native];h24=[];h25=[];h26=[];cancel=[];diag=[]
    for b,axis in AX[1:3]:
        for u in ['addr','code']:
            name=u+'_'+axis
            gates.append(add('natural_'+name,'natural',u,axis,b))
            k=add('K_'+name,'K',u,axis,b)
            v=add('V_'+name,'V',u,axis,b)
            (h24 if u=='addr' else h25).append(k-v if u=='addr' else v-k)
    for b,i in AX[1:3]:
        for t,j in AX[1:3]:
            key=i+'_'+j;bit=b^t
            add('natural_'+key,'natural','both',key,bit)
            x=add('double_'+key,'double','both',key,bit)
            if bit==0:cancel.append(x)
            else:
                ref=max((q[a]==y[ix^bit]).mean() for a in ['native','K_addr_'+i,'V_code_'+j])
                diag.append(x);h26.append(x-ref)
    assert len(val)==21 and len(gates)==5
    changes=dict(world=w,eligible=int(min(gates)>=.70),minimum=min(gates),native=native,
                 **{k:100*np.mean(v) for k,v in [('H24',h24),('H25',h25),('H26',h26)]},diag01=diag[0],diag10=diag[1],
                 cancel=np.mean(cancel),diagonal=np.mean(diag),replay_error=meta['max_error'],singles=meta['singles'])
    return val,changes
def run(at):
    if at=='smoke':
        print(summarize(ROOT/'local-engineering/cross02',82100)[1]);return
    src=ROOT/'e13/swap'/at;verified(src)
    for stage in ['dev','confirm']:
        dst=OUT/f'e13_swap_{stage}_{at}'
        assert dst.is_dir()
        rows=[];changes=[]
        for d in sorted((src/stage).iterdir()):
            if not d.is_dir():continue
            a,b=summarize(d/'Both',int(d.name));rows.extend(a);changes.append(b)
        arr=store(dst,'crossed',rows)
        v=store(dst,'crossed_checks',changes)
        n=len(v);assert n==(4 if stage=='dev' else 12)
        h={k:effect(v[k],121626,5) for k in ['H24','H25','H26']}
        guard=int(v.eligible.sum());ok=guard>=10
        h.update(qualified=guard,diagonal=float(v.diagonal.mean()),cancel=float(v.cancel.mean()),
                 axes=[float(v.diag01.mean()),float(v.diag10.mean())])
        h['joint']=bool(ok and min(h['axes'])>=.7 and h['cancel']>=.7 and all(h[k]['positive'] for k in ['H24','H25','H26']))
        immutable(dst/'crossed.json',h)
        print(stage,'qualified',guard,'joint',h['joint'])
        print(v.mean(numeric_only=True).round(5).to_string())
        print(arr.groupby('mode')[['match','original','branch','item','diagonal','outside']].mean().round(4))
if __name__=='__main__':run(sys.argv[1])
