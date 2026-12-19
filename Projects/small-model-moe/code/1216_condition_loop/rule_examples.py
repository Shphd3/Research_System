"""For the interactive example take all 42 rules of the first specified world.
Use actual fourth-template predictions and the exact joint plateaus from the frozen score.
"""
from examples import *
def bundle(exp,stage,attempt,dst):
    ver={'native':'Native','rotated':'Rotated'}.get(exp)
    slug=exp
    if ver:exp='e08'
    seed=2026123101 if ver else 2026120000+({'e05':{'dev':2601,'confirm':2701},'e06':{'dev':2801,'confirm':2901}}[exp][stage])
    src=ROOT/exp/stage/attempt/stage/str(seed)/(ver or 'P3')
    file=src/'measure.npz'
    lookup=manifest(exp,stage,attempt)
    ids=ensure(file,lookup)
    pack=ROOT/'inputs'/f'{exp}_{stage}'
    meta=load(src/'completed.json');arms=meta['arms']
    vocab=load(pack/'vocab.json')
    ip=pack/f'{seed}.npz'
    assert hashlib.sha256(ip.read_bytes()).hexdigest()==load(pack/'manifest.json')[ip.name]
    z=np.load(ip)
    f=np.load(file)
    a=f['history']
    r=f['rare'];c=f['reg']
    test=(z['bank'][int(ver=='Rotated')] if ver else z['bank'])[:,3,:]
    assert a.shape==(18 if ver else 19,65,192,4) and np.array_equal(a[...,2]==test[:,12],a[...,1].astype(bool))
    scores=pd.read_csv(OUT/f'{exp}_{stage}_{attempt}'/('cells.csv' if ver else ('by_cell.csv' if exp=='e05' else 'online_cells.csv')))
    if exp=='e05':scores=scores[scores.task=='P3']
    if ver:scores=scores[scores.rule==ver]
    scores=scores[scores.world==seed].set_index(['cell','arm'])
    def sentence(b):return ' '.join(vocab[t] for t in b[1:-1]).replace(' ,',',').replace(' .','.')
    q=[]
    for n in sorted(r):
        row=test[n];old=c[c%16==n%16]
        default=np.unique(test[old,12])
        assert len(default)==1 and row[12]!=default[0]
        item=dict(cell=int(n),town=vocab[row[2]],job=vocab[row[5]],default=vocab[default[0]],actual=vocab[row[12]],template=sentence(row),
            regular=sentence(test[min(old)]),n_regular=len(old),runs=[])
        for j,name in enumerate(arms):
            pred=a[j,:,n,2].astype(int)
            num=(1-a[j][:,old,1]).sum(1).astype(int)
            correct=(pred==row[12])&(num==0)
            ok=np.convolve(correct[1:].astype(int),np.ones(3,dtype=int),mode='valid')==3
            wt=int(np.where(ok)[0][0]+3) if ok.any() else 65
            anchor=scores.loc[(n,name)]
            assert wt==anchor.wait and bool(anchor.stable)==bool(ok[-1])
            item['runs'].append(dict(arm=name,wait=wt,stable=int(ok[-1]),pred=pred.tolist(),wrong=num.tolist(),
                pc=np.exp(-a[j,:,n,0].astype(float)).round(6).tolist()))
            if ver and j>=4:
                def gates(when):
                    row=f[when][j-4,n]
                    return [[int(k)+1,float(row[k])] for k in np.argsort(-row) if row[k]>0]
                item['runs'][-1].update(start=gates('start'),end=gates('final'))
        q.append(item)
    result=dict(source=str(file),sha256=ids,exp=slug,world=seed,stage=stage,arms=arms,vocab=vocab,selected=meta['base'],rules=q)
    (dst/f'rules_{slug}.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n')
    print(seed,len(q),q[0]['regular'],q[0]['template'],meta['base'])
    print([(z['arm'],z['wait'],z['stable']) for z in q[0]['runs']])
if __name__=='__main__':bundle(*sys.argv[1:4],Path(sys.argv[4]))
