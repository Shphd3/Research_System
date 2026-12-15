"""Audit one post hoc counterexample across all swaps and both orders. No parameter changes."""
import json
from choice_precision import *
from paired import records
def run():
    bank,test,_=records('qwen06')
    docs=[r for r in bank+test if r['kind']=='qa' and r['line'] in [269,270]]
    assert len(docs)==4 and set(d['subject'] for d in docs)=={'Trying'}
    ix=js(WORK/'matchCombined/index.json')
    seq=[ix['samples'][i]['line'] for i in ix['arrays']['test']]
    lo=seq.index(269)
    assert seq[lo:lo+2]==[269,270] and lo%2==0
    l=np.array(ix['full_lengths']['test']).reshape(160,3,2)[lo:lo+2]
    assert (l[...,0]==2).all() and (l[...,1]==4).all()
    s=pd.read_csv(OUT/'choice-by-fact.csv').query('line==269')
    assert len(s)==32 and s.original.all() and not s.switched.any()
    out=[]
    for seed in range(14301,14309):
        z=np.load(WORK/'matchCombined'/('trial_'+str(seed))/'scores.npz')
        for i,arm in enumerate(['shared','QK','V','all']):
            for j,line in enumerate([269,270]):
                for k,stage in enumerate(z['steps']):
                    for a,mode in enumerate(['orig','swap','neutral']):
                        r=z['full'][i,k,lo+j,a].astype(float)
                        a0=int(a==1)
                        top=r[1-a0]-r[a0]
                        out.append(dict(seed=seed,tag=arm,line=line,stage=stage,mode=mode,
                              answer=['Joanna Glass','John Dickson Carr'][a0],jonll=r[0,0],johnnll=r[1,0],
                              jo_first=r[0,1],john_first=r[1,1],full_gap=top[0],first_gap=top[1],
                              per_token_gap=(r[1-a0,0]/l[j,a,1-a0]-r[a0,0]/l[j,a,a0]),
                              probability_joanna=expit(r[1,0]-r[0,0])))
    e=pd.DataFrame(out); f=e.query("stage==160")
    assert len(f)==6*32
    for tag in s.itertuples():
        rows=f[(f.seed==tag.seed)&(f.tag==tag.tag)]
        assert abs(rows[rows['mode']=='orig'].jo_first.mean()-tag.nll)<.001
        assert abs(rows[rows['mode']=='swap'].full_gap.min()-tag.swap_gap)<1e-4
    g=f.groupby(['tag','mode'])[['full_gap','first_gap','per_token_gap']].agg(lambda x:float((x>0).mean())).reset_index()
    print(g.to_string(index=False))
    print(docs[-1]['prompt'])
    folder=WORK/'choiceCase2';folder.mkdir()
    articles=[dict(line=a['line'],exchange=a['changed'],prompt=a['prompt']) for a in docs]
    for name,panel in [('trying.csv',e.to_csv(index=False,float_format='%.12g')),('trying.jsonl',''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in articles))]:
        (folder/name).write_text(panel);(OUT/name).write_text(panel)
    dump(folder/'verified.json',dict(n=len(out),lines=[269,270],primary='full_gap',code=sha(Path(__file__))))
if __name__=='__main__':run()
