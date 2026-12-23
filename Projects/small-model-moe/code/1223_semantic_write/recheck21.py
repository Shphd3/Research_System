from runner21 import *
from statcommon import stats,writecsv,pack,hit
def web(n,f,s):
    dst=J/f'web_{s}.npz'
    if dst.exists():return
    from prepare import digest
    import csv
    wf=J.parent/'1223_write_mechanism'/'fresh.npz'
    assert sha(wf)==json.load(open(G/'web_assets.json'))['assets'][-1]['identity']['file_sha256']
    seq=np.load(wf)
    tab=[r for r in csv.DictReader(open(G.parent/'1223_write_mechanism/index.csv')) if r['panel']=='fresh']
    assert len(tab)==len(seq['ids'])==256
    assert all(int(r['row'])==j and digest(x)==r['prefix'] for r,x,j in zip(tab,seq['ids'],seq['row']))
    dat=collections.defaultdict(list)
    for i in range(0,256,32):
        ids=gpu(seq['ids'][i:i+32]);p=Replay(n,ids[:,:128])
        if not i:assert (f(n,p.x)-p.true).abs().max().item()<1e-4
        def gather(k,h):
            lp=n.head(n.nf(h[:,-32:])).log_softmax(-1)
            dat[k].append((-lp.gather(2,ids[:,97:,None])).squeeze(-1).cpu().numpy())
        gather('ref',p.true)
        for t,j,tag in [(5,4,'5_dn_'),(6,5,'6_dn_'),(6,4,'6_dn_first')]:
            k,v=p.mem[t];ko,vo=p.mem[j]
            for part,a,b in [('KF',ko,vo),('F',k,vo),('K',ko,v)]:
                gather(tag+part,p.suffix({t:(a,b)}))
    data={k:np.concatenate(v) for k,v in dat.items()}
    save(dst,{k:v if k=='ref' else v-data['ref'] for k,v in data.items()})
    print('web done',s,flush=True)
def old(n,f,a,s):
    dst=J/f'old_{key(a,s)}.npz'
    if dst.exists():return
    n.ffn.forward=n.ffn.original21
    task=Tasks('questions');out={}
    for i,b in enumerate(task.batches()):
        x=f(n,b.x)
        def add(k,y):
            arr=out.setdefault(k,task.empty())
            np.add.at(arr,b.targets,b.score(n,y))
        add('lp',x)
        if a=='full':
            p=Replay(n,b.x)
            assert (p.true-x).abs().max().item()<1.e-4
            add('KF4',p.suffix({6:p.mem[4]}));add('KF5',p.suffix({6:p.mem[5]}))
    save(dst,dict(**{k:v.reshape(-1,2) for k,v in out.items()},**task.meta()))
    print('original implementation done',a,s,flush=True)
def tables():
    rows=[];comp=[]
    for s in [500,1000,3000,6000]:
        p=J.parent/'1223_write_mechanism'/f'full-{s}_fresh.npz' if s<3000 else J/f'web_{s}.npz'
        if not p.is_file():continue
        z=np.load(p)
        assert z['ref'].shape==(256,32)
        for k in ['K','F','KF']:
            a,b,c=[z[tag+k].astype('d').mean(-1) for tag in ['5_dn_','6_dn_','6_dn_first']]
            for cond,u in [('5read4',a),('6read5',b),('6read4',c),('same_reader',c-b),('adjacent',a-b)]:
                rows.append(dict(step=s,replace=k,which=cond,targets=8192,original_loss=z['ref'].mean(),n_positive=int((u>0).sum()),**stats(u,1)))
    for a,s in [('base',61036),('full',3000),('full',6000)]:
        src=J/f'old_{key(a,s)}.npz'
        if not src.exists():continue
        alt=np.load(src)
        for k in (['lp'] if a=='base' else ['lp','KF4','KF5']):
            z=np.load(path(a,s,'questions') if k=='lp' else J/f'h3_full_{s:06}_6_questions_plain.npz')
            v=[pack(x[k][:,0]-x[k][:,1]) for x in [z,alt]]
            for g in range(3):
                x,y=[u[...,g] for u in v]
                comp.append(dict(model=a,step=s,k=k,level=g+1,main=hit(x).mean(),alt=hit(y).mean(),different=int((hit(x)!=hit(y)).sum()),meanabs=abs(x-y).mean(),peak=abs(x-y).max(),**stats((x-y).mean(-1))))
    if rows:writecsv('web.csv',rows)
    if comp:writecsv('numerics.csv',comp)
@torch.no_grad()
def run(spec):
    init()
    for a,s in points(spec):
        n,f=load(a,s)
        if a=='full':web(n,f,s)
        old(n,f,a,s)
        del n,f;gc.collect();torch.cuda.empty_cache()
    tables()
if __name__=='__main__':run(sys.argv[1])
