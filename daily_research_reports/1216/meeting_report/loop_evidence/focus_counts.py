"""Audit existing E13 saved rows. This code runs no model and makes no new interventions."""
import csv, json, hashlib
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
base=Path('/data/250010109/MoE_Router/experiments/1216_condition_loop')
src=base/'analysis/e13_shared_confirm_r01'
def loadcsv(name):
    return list(csv.DictReader((src/name).open()))
reported={(int(t['world']),t['arm'],int(t['loop']),t['kind']):t for t in loadcsv('shared.csv') if t['field']=='branch'}
hashes={(int(t['world']),t['arm']):t['sha256'] for t in loadcsv('restored.csv')}
names=['original','reverse','alias','direct','delta','random']
records=[]
worlds=range(82201,82213)
for w in worlds:
    arm='Rec'
    fn=src/f'{w}_{arm}.npz'
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==hashes[w,arm]
    with np.load(fn) as z, np.load(base/f'e13/confirm/r01/confirm/{w}/{arm}/rare_8192.npz') as original:
        ids=z['indices']
        flip=np.arange(1024)^8
        assert len(set(ids.tolist()))==1024 and len(set(z['table'].tolist()))==64
        assert (ids[flip]==(ids^8)).all() and (z['table']==z['table'][flip]).all()
        assert (original['obj'][ids]==original['obj'][ids[flip]]).all()
        assert (original['branch'][ids]!=original['branch'][ids[flip]]).all()
        assert (original['gold'][ids]==z['gold']).all()
        y=z['gold'][flip,None]; target=original['target'][ids[flip],None]
        for loop in [1,3]:
            pred=z['pred'+str(loop)][:,0]; win=z['winner'+str(loop)][:,0]
            assert (pred[:,0]==original['pred'][ids]).all()
            for i,tag in enumerate(names):
                s=slice(i,i+1 if i<5 else 21)
                loc=win[:,s]==target; ans=pred[:,s]==y
                rec=reported[w,arm,loop,tag]
                np.testing.assert_allclose([loc.mean(),ans.mean()],[float(rec['selection']),float(rec['answer'])],atol=1e-10)
                joint=loc&ans
                # True change of both winners is a stricter event than targeting the other cell.
                changed=joint&(win[:,0:1]!=target)&(pred[:,0:1]!=y)
                hitold=(win[:,0:1]==original['target'][ids,None])&(pred[:,0:1]==z['gold'][:,None])
                counts={k:int(x.sum()) for k,x in dict(loc=loc,word=ans,joint=joint,onlyloc=loc&~ans,onlyword=ans&~loc,neither=~loc&~ans,changed=changed,from_correct=hitold&joint).items()}
                records.append(dict(world=w,after=loop,tag=tag,trials=int(ans.size),**counts))
        if w==82201:
            j=80; assert ids[j]==352 and z['table'][j]==22
            v=json.loads((base/'inputs/e13_confirm/vocab.json').read_text())
            raw=np.load(base/'inputs/e13_confirm/82201/rare.npz')['x'][176]
            assert list(map(v.__getitem__,raw[7:32:8]))==['white','red','blue','pink']
            assert v[raw[37]]=='ring' and v[raw[40]]=='South'
            sample=dict(world=w,table=22,input=' '.join(v[x] for x in raw),positions=[7,15,23,31],gold=v[z['gold'][j]],alternative=v[y[j,0]])
            for step in [1,3]:
                sample[str(step)]=[dict(tag=tag,loc=int(z['winner'+str(step)][j,0,i]),word=v[z['pred'+str(step)][j,0,i]]) for i,tag in enumerate(names[:5])]
stats=[]
for step in [1,3]:
    for tag in names:
        rows=[r for r in records if (r['after'],r['tag'])==(step,tag)]
        total=sum(r['trials'] for r in rows)
        one=dict(after=step,tag=tag,trials=total)
        assert len(rows)==12
        for k in ['loc','word','joint','onlyloc','onlyword','neither','changed','from_correct']:
            counts=np.array([r[k] for r in rows])
            one[k]=int(counts.sum())
            one[k+'_pct']=100*one[k]/total
        assert one['joint']+one['onlyloc']+one['onlyword']+one['neither']==total
        stats.append(one)
a,b=stats[4:6]
assert a['joint']==10665 and a['trials']==12288 and b['joint']==137 and b['trials']==196608
for r in stats:
    if r['tag'] in ['delta','random','direct']:print(r['after'],r['tag'],[round(r[k+'_pct'],4) for k in ['loc','word','joint','changed','from_correct']],r['word'])
print(sample)
for name,entries in [('counts',records),('rates',stats)]:
    with (out/f'focus_{name}.csv').open('w') as dst:
        writer=csv.DictWriter(dst,fieldnames=entries[0].keys());writer.writeheader();writer.writerows(entries)
(out/'focus_case.json').write_text(json.dumps(sample,ensure_ascii=False,indent=1))

# Check the two individual query edits and their composition against stored predictions.
# This repeats the scoring only. No new evaluation or fitting is performed.
edits = ['branch','item','joint']
all_stats={(int(t['world']),int(t['loop']),t['field'],t['kind']):t
           for t in loadcsv('shared.csv') if t['arm']=='Rec'}
fields=[]; exposures=[]
for w in worlds:
    directory=base/'inputs/e13_confirm'/str(w)
    with np.load(directory/'train.npz') as train:
        x=train['x']
        # Read both fields from literal tokens. Each queried entry has one supervised code per pass.
        b=x[np.arange(len(x)),2+8*train['target']].astype(int)
        i=x[:,37].astype(int)
        assert len(x)==65536 and (x[np.arange(len(x)),7+8*train['target']]==train['y']).all()
        freq=np.bincount(16*(b-15)+i-39,minlength=128).reshape(8,16)*8
        assert (freq.sum(1)==65536).all() and (freq.sum(0)==32768).all()
        assert (freq==256).sum()==32 and (freq==5376).sum()==96
        if w==82201:
            assert (b[x[:,40]==v.index('South')]==v.index('Elm')).all()
            assert freq[v.index('Elm')-15,v.index('ring')-39]==256
        for bi,oi in np.ndindex(freq.shape):
            exposures.append(dict(world=w,store=v[bi+15],item=v[oi+39],store_questions=freq[bi].sum(),
                                  item_questions=freq[:,oi].sum(),pair_questions=freq[bi,oi],all_questions=int(freq.sum())))
    with np.load(src/f'{w}_Rec.npz') as z, np.load(base/f'e13/confirm/r01/confirm/{w}/Rec/rare_8192.npz') as orig:
        ids=z['indices']; ix=np.arange(len(ids))
        for loop in [1,3]:
            for col,(field,bit) in enumerate(zip(edits,(8,1,9))):
                assert np.array_equal(ids[ix^bit],ids^bit)
                y=z['gold'][ix^bit,None]; pos=orig['target'][ids^bit,None]
                assert (z['table']==z['table'][ix^bit]).all()
                assert ((orig['branch'][ids]!=orig['branch'][ids^bit])==bool(bit&8)).all()
                assert ((orig['obj'][ids]!=orig['obj'][ids^bit])==bool(bit&1)).all()
                for tag in ('delta','random','direct','original'):
                    j=names.index(tag); sel=slice(j,j+1 if j<5 else 21)
                    pred=z['pred'+str(loop)][:,col,sel]; win=z['winner'+str(loop)][:,col,sel]
                    loc=win==pos; ans=pred==y; diag=pred==z['gold'][ix^9,None]
                    old=all_stats[w,loop,field,tag]
                    np.testing.assert_allclose([loc.mean(),ans.mean(),diag.mean()],
                       [float(old[k]) for k in ('selection','answer','diagonal')],atol=1e-10)
                    fields.append(dict(world=w,after=loop,field=field,tag=tag,trials=int(ans.size),
                                     next_top=int(loc.sum()),answer=int(ans.sum()),intersection=int((ans&loc).sum()),
                                     fourth_cell=int(diag.sum())))
                    if w==82201 and tag!='random':
                        sample.setdefault('ops',{})[f'{loop}_{field}_{tag}']=dict(
                            word=v[pred[80,0]],loc=int(win[80,0]),target=v[y[80,0]],goal=int(pos[80,0]))
                        if loop==1 and tag=='delta':assert v[pred[80,0]]==['white','red','blue'][col]
for name,entries in [('exposure',exposures),('operations',fields)]:
    with (out/f'focus_{name}.csv').open('w') as dst:
        writer=csv.DictWriter(dst,fieldnames=entries[0].keys());writer.writeheader();writer.writerows(entries)
(out/'focus_case.json').write_text(json.dumps(sample,ensure_ascii=False,indent=1))
for field in edits:
    for tag in ['delta','random']:
        z=[t for t in fields if (t['field'],t['after'],t['tag'])==(field,1,tag)]
        print(field,tag,[(key,sum(t[key] for t in z),round(sum(t[key] for t in z)*100/sum(t['trials']for t in z),3))
          for key in ('answer','next_top','intersection','fourth_cell')])
