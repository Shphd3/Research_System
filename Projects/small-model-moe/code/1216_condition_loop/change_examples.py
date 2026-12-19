"""Expose one prespecified full 16-question table per world for the offline companion."""
from measure import *
from examples import ensure
from contextlib import ExitStack
SOURCES=['shared','word','position']
def extract(dest,stage,at):
    books={k:pd.read_csv(OUT/f'e13_{k}_{stage}_{at}'/'restored.csv').set_index(['world','arm']) for k in SOURCES}
    vocab=load(ROOT/'inputs'/f'e13_{stage}'/'vocab.json')
    wds=sorted(set(books['word'].index.get_level_values(0)))
    allCases={a:[] for a in ('Both','Novel','Rec','J')}
    origins=[]
    def sentence(x):return ' '.join(vocab[k] for k in x).replace(' .','.').replace(' ?','?')
    for a in allCases:
        for w in wds:
            h=[]
            with ExitStack() as stack:
                for k in SOURCES:
                    ref=a if k=='shared' or a in ('Both','Novel') else 'Both'
                    row=books[k].loc[(w,ref)];inp=Path(row.file)
                    assert hashlib.sha256(inp.read_bytes()).hexdigest()==row.sha256
                    h.append(stack.enter_context(np.load(inp)))
                    if ref==a:origins.append(dict(world=w,arm=a,source=k,location=str(inp),sha256=row.sha256))
                base,syn,path=h
                assert np.array_equal(base['indices'],syn['index']) and np.array_equal(syn['index'],path['indices'])
                assert np.array_equal(base['gold'],syn['gold']) and np.array_equal(syn['gold'],path['gold'])
                x=syn['base_x'][:16];xq=syn['query_x'][:16]
                assert np.all(base['table'][:16]==base['table'][0])
                assert np.array_equal(x[:,37],xq[:,39]) and np.array_equal(x[:,40],xq[:,36])
                rs=[]
                for pos in range(7,32,8):
                    rs.append(dict(branch=vocab[x[0,pos-5]],item=vocab[x[0,pos-3]],answer=vocab[x[0,pos]],
                                   sentence=sentence(x[0,pos-6:pos+2])))
                qs=[]
                for i in range(16):
                    g=base['gold'][i];word=vocab[g]
                    row=[j for j,k in enumerate(rs) if k['answer']==word]
                    assert len(row)==1 and rs[row[0]]['item']==vocab[x[i,37]]
                    sample=dict(alias=vocab[x[i,40]],branch=rs[row[0]]['branch'],item=vocab[x[i,37]],answer=word,
                                row=row[0],query=sentence(x[i,33:]),revised=sentence(xq[i,33:]),
                                original=vocab[syn['base_static'][i]],fixed=vocab[syn['query_static'][i]])
                    results={}
                    for num,bit in enumerate([8,1,9]):
                        outcomes=[]
                        for step in [1,3]:
                            pred=base['pred'+str(step)][i,num]
                            if a not in ('Both','Novel'):sample['original']=vocab[base['pred1'][i,0,0]]
                            assert vocab[pred[0]]==sample['original']
                            outcomes.append(dict(actual=vocab[pred[4]],reverse=vocab[pred[1]],direct=vocab[pred[3]],
                                           hits=int((pred[5:]==base['gold'][i^bit]).sum()),
                                           row=int(base['winner'+str(step)][i,num,4])))
                        results[str(bit)]=outcomes
                    sample['moves']=results
                    if a in ('Rec','J'):
                        sample.pop('fixed');sample.pop('revised')
                        qs.append(sample)
                        continue
                    sample['read']={k:dict(pred=vocab[path[k][i]],weight=float(path['w_'+k][i])) for k in
                                ('new','K','V','old','swap','mean','none','at37','at40')}
                    assert sample['read']['K']['weight']==sample['read']['old']['weight']
                    assert sample['read']['V']['weight']==sample['read']['new']['weight']
                    qs.append(sample)
                allCases[a].append(dict(world=int(w),table=int(base['table'][0]),records=rs,queries=qs))
    assert len(allCases['Both'])==(12 if stage=='confirm' else 4)
    for a,worlds in allCases.items():
        for ex,ref in zip(worlds,allCases['Both']):
            for field in ('world','table','records'):assert ex[field]==ref[field]
            for raw,baseline in zip(ex['queries'],ref['queries']):
                for f in ('answer','query','row','item','branch'):assert raw[f]==baseline[f]
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'changes.json').write_text(json.dumps(allCases,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    store(dest,'changes_provenance',origins)
    print(len(wds),'worlds, each',len(rs),'records,',len(qs),'questions, all verified.')
if __name__=='__main__':extract(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
