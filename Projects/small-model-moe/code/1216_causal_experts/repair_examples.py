"""Two retrospective natural-language examples. Selection uses the sign of the effect."""
from util import ROOT,HERE,sha,save,seal,shutil,json,np
from real_results import verify


def extract():
    from tokenizers import Tokenizer
    d=ROOT/'a8prep_b32'
    y=ROOT/'a8replay'
    model=verify(d)
    evidence=verify(y)
    assert evidence['source']==sha(d/'manifest.json')
    verify(ROOT/'a8')
    source=ROOT/'corpus_second/eval.npy'
    assert sha(source)==model['holdout']
    table=np.load(source)
    tok=Tokenizer.from_file(str(ROOT/'text/tokenizer.json'))
    rows=np.load(d/'rows.npz')
    ae=np.load(d/'edit_sae61.npz')
    examples=[]
    for i,left,donor,word in [(22125,'I cant say what is','there is',' happening'),
                              (8225,'National Bureau of','related to the topic of',' Econom')]:
        receiver,foreign,t=[int(rows[k][i]) for k in ('doc','other','pos')]
        q,r=table[receiver],table[foreign]
        assert rows['fresh'][i] and rows['low'][i]
        assert q[t]==r[t]==rows['source'][i] and q[t+1]==rows['target'][i]
        assert tok.decode(q[:t+1].tolist()).endswith(left)
        assert tok.decode(r[:t+1].tolist()).endswith(donor)
        assert tok.decode([int(q[t+1])])==word
        assert q[t+1] not in q[:t+1]
        xy=[]
        for lab in evidence['labels']:
            with np.load(y/(lab+'.npz')) as losses, np.load(d/(lab+'.npz')) as gates:
                loss=float(losses['loss'][i])
                xy.append(dict(key=lab,loss=loss,p_true=float(np.exp(-loss)),
                            overlap=int(gates['overlap'][i]),gate_mse=float(gates['mse'][i])))
        lookup={x['key']:x for x in xy}
        assert (lookup['sae614']['loss']<lookup['donor']['loss'])==(i==22125)
        assert lookup['sae614']['gate_mse']<lookup['donor']['gate_mse']
        examples.append(dict(row=i,receiver=receiver,donor=foreign,position=t,source=int(q[t]),
                source_text=tok.decode([int(q[t])]),answer=int(q[t+1]),answer_text=word,
                prefix=left,other=donor,features=ae['indices'][i].tolist(),
                coefficients=ae['amplitude'][i].tolist(),residual=ae['remaining'][i].tolist(),scores=xy))
    p=ROOT/'a8examples'
    p.mkdir()
    save(p/'examples.json',examples)
    shutil.copy(HERE/'repair_examples.py',p)
    seal(p,dict(replay=sha(y/'manifest.json'),note='retrospective illustrative examples of low first tokens'))


if __name__=='__main__':extract()

