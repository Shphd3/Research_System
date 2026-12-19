"""Make real, replayable examples from answers and the registered round interventions.
Selection rule: every confirmation world, first remaining held-out rare table. No request for success.
"""
from measure import *
def ensure(path,man):
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    assert h==man[str(path)]
    return h
def manifest(exp,stage,at):
    return {m['path']:m['sha256'] for m in load(ROOT/'registry'/f'analysis_cl_{exp}_{stage}_20261216_{at}.json')['members']}
def four(x):return np.arange(7,32,8)
def load_table(qry,w,source,vocab,scores):
    tid=int(qry['table'][0]);raw=source/'rare.npz'
    meta=load(source/'checks.json')
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta['sha256']['rare.npz']
    z=np.load(raw)
    seedrows=z['x'][z['table']==tid]
    assert len(seedrows)==8
    x=seedrows.repeat(2,0)
    idx=four(x)
    r=x[:,idx-3]
    for a in range(1,16,2):
        alternate=np.unique(r[a][r[a]!=x[a,37]])
        assert len(alternate)==1
        x[a,37]=alternate[0]
    assert np.array_equal(x[:,idx],qry['records'][:16])
    assert np.array_equal(x[:,idx-5],qry['branchpos'][:16])
    assert np.array_equal(x[:,idx-3],qry['objpos'][:16])
    assert np.array_equal(x[:,37]-39,qry['obj'][:16])
    values=[]
    choices=[]
    for j in idx:
        t=list(map(int,x[0,j-5:j+1]))
        values.append(dict(branch=vocab[t[0]],item=vocab[t[2]],answer=vocab[t[-1]],sentence=' '.join(vocab[k] for k in [x[0,j-6],*t])+'.'))
    for j in range(16):
        target=int(qry['target'][j])
        assert x[j,idx[target]]==qry['gold'][j] and x[j,idx[target]-3]==x[j,37]
        sent=' '.join(vocab[v] for v in x[j,33:]).replace(' ?','?')
        sc=qry['score'][j]
        choices.append(dict(index=j,alias=vocab[x[j,40]],branch=values[target]['branch'],item=vocab[x[j,37]],
            question=sent,target=target,answer=vocab[qry['gold'][j]],prediction=vocab[qry['pred'][j]],
            row_choice=sc.argmax(1).astype(int).tolist(),p_correct=float(qry['ptrue'][j])))
    for pos,bit in [(40,8),(37,1),(40,4)]:
        v=np.arange(16)^bit
        assert ((x!=x[v]).sum(1)==1).all() and (x[:,pos]!=x[v,pos]).all()
    return dict(world=w,table=tid,records=values,queries=choices,regular=scores[0],rare=scores[1])
def examples(dst,exp,training,sw=None):
    stage='confirm';tag={'e11':'J','e13':'Both','e15':'Rec'}[exp]
    inp=ROOT/'inputs'/f'{exp}_{stage}'
    vocab=load(inp/'vocab.json')
    prefix=ROOT/exp/stage/training/stage
    lookup=manifest(exp,stage,training)
    if sw:swlookup=lookup if exp=='e15' else manifest(exp,'swap',sw)
    rows=[];hashes=[];crosschecks=[]
    for q in sorted(prefix.iterdir()):
        if not q.is_dir():continue
        w=int(q.name);base=q/tag
        src=base/'rare_8192.npz'
        hashes.append(dict(path=str(src),sha256=ensure(src,lookup)))
        x=np.load(src);perf=load(base/'result_8192.json')
        d=load_table(x,w,inp/q.name,vocab,[float(perf[p]['acc']) for p in ['regular','rare']])
        if sw:
            rfile=base/'rounds.npz' if exp=='e15' else ROOT/exp/'swap'/sw/stage/q.name/tag/'rounds.npz'
            hashes.append(dict(path=str(rfile),sha256=ensure(rfile,swlookup)))
            pairs=np.load(rfile)
            assert np.array_equal(x['table'],pairs['table']) and np.array_equal(x['gold'],pairs['gold'])
            # Baseline was scored in 384-row batches. The counterfactual forward
            # re-evaluates complete original and changed contexts in batches of 256.
            # Check near ties between runs independently of the exact within-run endpoint checks.
            src_pred=pairs['branch_old']
            bad=np.flatnonzero(x['pred']!=src_pred)
            assert not len(bad[bad<16]),'first displayed table differs between runs'
            margins=[]
            for j in bad:
                i1,i2=int(x['pred'][j]),int(src_pred[j])
                assert min(i1,i2)>=55
                gap=float(x['logits'][j,i1-55]-x['logits'][j,i2-55])
                assert 0<=gap<1e-4,(w,j,gap)
                margins.append(gap)
            crosschecks.append(dict(world=w,n=len(src_pred),differences=len(bad),
                 changed_accuracy=int(np.sum((x['pred']==x['gold'])!=(src_pred==x['gold']))),
                 displayed_changed=0,maximum_gap=max(margins,default=0),indices=','.join(map(str,bad)),
                 first=','.join(map(str,x['pred'][bad])),second=','.join(map(str,src_pred[bad]))))
            for kind in pairs['kinds']:
                assert np.array_equal(src_pred,pairs[kind+'_old'])
                assert np.array_equal(pairs[kind+'_old'],pairs[kind+'_pred'][:,0])
                assert np.array_equal(pairs[kind+'_new'],pairs[kind+'_pred'][:,15])
                for j in range(16):
                    p=d['queries'][j]
                    qbit=dict(branch=8,item=1,alias=4,code_branch=8,code_item=1)[kind]
                    assert pairs[kind+'_dst'][j]==x['gold'][j^qbit]
                    p.setdefault("switch",{})[str(kind)]=[vocab[i] for i in pairs[kind+'_pred'][j,:16]]
            for j,p in enumerate(d['queries']):
                assert all(isinstance(p[k],str) for k in ('branch','item','alias'))
                assert all(len(v)==16 and v[0]==p['prediction'] for v in p['switch'].values())
                assert len(p['switch'])==5
                for k,bit in [('branch',8),('item',1),('alias',4)]:
                    assert p['switch'][k][15]==d['queries'][j^bit]['prediction']
            if exp in ('e13','e15'):
                cp=rfile.parent/'crossed.npz'
                hashes.append(dict(path=str(cp),sha256=ensure(cp,swlookup)))
                content=dict(np.load(cp))
                assert np.array_equal(content['native'],src_pred) and np.array_equal(content['gold'],x['gold'])
                for j,p in enumerate(d['queries']):
                    p['crossed']={k:vocab[int(a[j])] for k,a in content.items() if k.startswith(('K_','V_','double_','natural_')) or k=='native'}
                    assert len(p['crossed'])==21
        rows.append(d)
        print(w,d['table'],[(d['queries'][i]['answer'],d['queries'][i]['prediction']) for i in [0,1,8,9]])
    assert len(rows)==12
    if sw:
        sub='paths' if exp=='e11' else 'swap'
        store((OUT/f'e15_confirm_{training}' if exp=='e15' else OUT/f'{exp}_{sub}_confirm_{sw}'),'native_replay',crosschecks)
    packet=dict(task=exp,arm=tag,worlds=rows,sources=hashes,crosschecks=crosschecks)
    (dst/('table_'+exp+'.json')).write_text(json.dumps(packet,ensure_ascii=False,separators=(',',':'))+'\n')
    return rows
if __name__=='__main__':examples(Path(sys.argv[1]),*sys.argv[2:])
