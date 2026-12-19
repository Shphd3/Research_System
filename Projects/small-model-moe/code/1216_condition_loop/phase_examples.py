"""Export every model's first new low-frequency table, preserving native order and all 16 questions."""
from measure import *
def main(target,at):
    source=OUT/f'timing_all_confirm_{at}'
    df=pd.read_csv(source/'worlds.csv')
    inputs=ROOT/'inputs/e15_timing'
    vocab=load(inputs/'vocab.json')
    res={}
    for k,rows in df[df.selected].groupby('cohort'):
        group=[]
        for a in rows.itertuples():
            folder=OUT/f'{"e13" if k=="earlier" else "e15"}_timing_confirm_{at}'/f'{a.model}_{a.world}'
            state=load(folder/'selection.json')
            file=inputs/f'{a.world}.npz'
            assert hashlib.sha256(file.read_bytes()).hexdigest()==state['table'] and a.choice==state['pick']
            with np.load(file) as q:x=q['rare_x'][:16];t=q['rare_target'][:16]
            with np.load(folder/'low.npz') as q:truth=q['gold'][:16];scores={n:q[n][:16] for n in q.files}
            fields=np.array([t+j for t in [2,10,18,26] for j in [0,2,5]])
            assert len(set(truth))==4 and (x[:,fields]==x[:1,fields]).all()
            assert set(np.where((x[:,:33]!=x[:1,:33]).any(0))[0])=={5,13,21,29}
            rec=[]
            for b in [7,15,23,31]:rec.append(dict(branch=vocab[x[0,b-5]],item=vocab[x[0,b-3]],answer=vocab[x[0,b]]))
            queries=[]
            for i in range(16):
                row=rec[t[i]]
                assert row['answer']==vocab[truth[i]] and row['item']==vocab[x[i,37]]
                item=dict(index=i,target=int(t[i]),answer=row['answer'],branch=row['branch'],item=row['item'],
                          alias=vocab[x[i,40]],question=' '.join(vocab[l] for l in x[i,33:]).replace(' ?','?'),
                          prediction=vocab[scores['native'][i]])
                item['result']={name:vocab[value[i]] for name,value in scores.items() if name.startswith('r')}
                assert len(item['result'])==24
                queries.append(item)
            group.append(dict(world=a.world,records=rec,choice=int(a.choice),c2=a.cal2,c3=a.cal3,
                 both=a.diagonal,answers=queries,source=str(folder/'low.npz'),sha256=hashlib.sha256((folder/'low.npz').read_bytes()).hexdigest()))
        res[k]=group
    assert len(res)==3 and all(len(v)==12 for v in res.values())
    (Path(target)/'phase_examples.json').write_text(json.dumps(res,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':main(*sys.argv[1:])
