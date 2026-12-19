"""Aggregate frozen paired intervention arrays. Sensitivities stay descriptive."""
from measure import *
def score(root,stage,source,dst):
    ref=pd.read_csv(source/'gates.csv').set_index('world').sort_index()
    allswap=[];strata=[];allpath=[];rd=[];checks=[]
    for w in sorted((root/stage).iterdir()):
        if not w.is_dir():continue
        dr=w/'J'
        seed=int(w.name)
        ck=load(dr/'paths.json')
        assert max(ck.values())<1e-4
        checks.append(dict(world=seed,**ck))
        log=pd.read_csv(dr/'paired.csv')
        with np.load(dr/'paired.npz') as x:
            p=x['trial'].astype(float)
            assert p.shape==(3,8192,6,13)
            assert np.isfinite(p).all()
            assert np.allclose(p[:,:,1,7],p[:,:,5,7],atol=1e-5)
            v=log[x['fields'].tolist()].to_numpy()
            assert np.allclose(p.mean(1).reshape(-1,13),v)
            for j,mask in enumerate([(np.arange(p.shape[1])&4)==0,(np.arange(p.shape[1])&4)>0]):
                for t in range(3):
                    for y,tag in enumerate(x['arm']):
                        strata.append(dict(seed=seed,alias=j,loop=t+1,kind=tag,n=int(mask.sum()),**dict(zip(x['fields'],p[t,mask,y].mean(0)))))
        allswap.append(log)
        paths=pd.read_csv(dr/'paths.csv')
        for panel in ['regular','rare']:
            with np.load(dr/f'paths_{panel}.npz') as x:
                raw=x['metrics'].astype(float)
                assert np.isfinite(raw).all()
                assert np.array_equal(x['native_logits'].argmax(1),x['original'])
                assert np.allclose(raw.mean(0),paths[paths.panel==panel][x['fields'].tolist()].to_numpy())
                for j,(axis,part) in enumerate(zip(x['axis'],x['part'])):
                    idx=np.arange(len(raw))
                    gold=x['gold'][idx^dict(branch=8,item=1,alias=4,mask=0)[axis]]
                    assert np.array_equal(gold==x['pred'][:,j],raw[:,j,0])
                    if axis=='branch' and part=='end3' and panel=='rare':
                        assert np.array_equal(x['pred'][:,j]==gold,p[2,:,2,1])
                for k,a in enumerate(x['readout'].astype(float).mean(0)):
                    rd.append(dict(seed=seed,panel=panel,loop=k+1,**dict(zip(x['read_names'],a))))
                if panel=='rare':assert np.array_equal(x['original']==x['gold'],p[2,:,0,3])
        allpath.append(paths)
    swap=store(dst,'cross',pd.concat(allswap))
    store(dst,'alias',strata)
    path=store(dst,'paths',pd.concat(allpath))
    store(dst,'checks',checks)
    info=store(dst,'loops',rd)
    main=swap[swap.loop==3]
    def item(arm):return main[main.kind==arm].sort_values('seed').set_index('seed')
    orig=item('orig');cross=item('cross');random=item('random')
    assert np.array_equal(ref.index,cross.index)
    base=ref.J_pass
    decode=(orig.decode_source>=.8)&(orig.decode_item>=.8)&(cross.decode_dest>=.8)&(cross.decode_item>=.8)
    both=base&decode
    gain=100*(cross.new_evidence-random.new_evidence)
    h2=effect(gain,121608,5)
    h2.update(original_branch=orig.decode_source.mean(),original_item=orig.decode_item.mean(),new_branch=cross.decode_dest.mean(),preserved_item=cross.decode_item.mean(),base=int(base.sum()),decode=int(decode.sum()),joint=int(both.sum()),orig=orig.new_evidence.mean(),cross=cross.new_evidence.mean(),random=random.new_evidence.mean(),answer=bootstrap(100*(cross.new_answer-random.new_answer),121608),pass_all=bool(both.sum()>=10 and h2['positive']),ceiling=100*(1-random.new_evidence.mean()))
    store(dst,'guards',pd.DataFrame(dict(world=ref.index,base=base,decode=decode,qualified=both,source=orig.decode_source,orig_i=orig.decode_item,b=cross.decode_dest,i=cross.decode_item,rand=random.new_evidence,move=cross.new_evidence,rand_answer=random.new_answer,move_answer=cross.new_answer,delta=gain)).reset_index(drop=True))
    a=path.groupby(['panel','axis','part']).mean(numeric_only=True).reset_index()
    a['converted_when_both_correct']=a.nconv/a.ndual
    store(dst,'mean_path',a)
    store(dst,'mean_cross',swap.groupby(['loop','kind']).mean(numeric_only=True).reset_index())
    store(dst,'mean_loops',info.groupby(['panel','loop']).mean(numeric_only=True).reset_index())
    tests=[]
    for label,ch in itertools.product(['regular','rare'],['branch','item','alias','mask']):
        sub=path[(path.axis==ch)&(path.panel==label)]
        table=sub.pivot(index='seed',columns='part',values='dest')
        pairs=[('G','F'),('G','native'),('B','native'),('I','native')] if ch=='mask' else [('end3','end1'),('end3','prefix3'),('q4','unchanged'),('q4','native'),('native','noq4')]
        for n,m in pairs:
            tests.append(dict(panel=label,axis=ch,left=n,right=m,**bootstrap(100*(table[n]-table[m]),121608)))
    store(dst,'extra',tests)
    immutable(dst/'H2.json',h2)
    print('H2',stage,h2)
    print(a[a.panel=='rare'][['axis','part','dest','source','converted_when_both_correct']].round(4).to_string(index=False))
def main():
    attempt,dev,confirm=sys.argv[1:4]
    root=ROOT/'e11/swap'/attempt
    verified(root)
    for tag,at in [('dev',dev),('confirm',confirm)]:
        folder=OUT/f'e11_paths_{tag}_{attempt}'
        folder.mkdir(parents=True,exist_ok=True)
        score(root,tag,OUT/f'e11_{tag}_{at}',folder)
if __name__=='__main__':main()
