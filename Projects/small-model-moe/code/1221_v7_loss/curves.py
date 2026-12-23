"""Read the three live d384 training streams once and plot their actual observations."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,math,csv,statistics,sys
from html import escape
R=Path('/data/250010109/MoE_Router/experiments')
D=Path(sys.argv[1]); D.mkdir(parents=True,exist_ok=True)
colors={'base':'#3657B5','unet2':'#00796F','nomix':'#B25020'}
names=dict(base='V7 Base',unet2='V7 Unet2',nomix='V7 NoMix')
def read(k):
    folder=R/('1220_nomix' if k=='nomix' else '1220_pair')/'d384'
    run=folder/('run_'+k)
    cfg=json.loads((run/'config.json').read_text())
    for src in ['runner.py','pair_single.py','v7_arch.py']:
        assert hashlib.sha256((folder/'src'/src).read_bytes()).hexdigest()==cfg['source_sha256'][src]
    log,=(run/k).glob('*.jsonl')
    raw=log.read_bytes().rsplit(b'\n',1)[0]+b'\n'
    start,*a=map(json.loads,raw.splitlines())
    assert start['resume_step']==0 and start['arm']==k
    assert cfg['model']['stride']==(2 if k=='unet2' else 1)
    smoke=json.loads((run/'smoke.json').read_text())
    train=[t for t in a if t['event']=='train']; val=[t for t in a if t['event']=='eval']
    assert all(t['step']==i and t['effective_tokens']==130944 and t['tokens_seen']==130944*i and math.isfinite(t['loss']) for i,t in enumerate(train,1))
    assert all(t['eval_targets']==1024*1023 and t['tokens_seen']==130944*t['step'] for t in val)
    assert [t['step'] for t in val]==[250]+list(range(500,val[-1]['step']+1,500))
    for t in val:
        assert abs(sum(v*n for v,n in zip(t['buckets'],t['bucket_targets']))/t['eval_targets']-t['loss'])<1e-9
    meta=dict(file=str(log),prefix_bytes=len(raw),prefix_sha256=hashlib.sha256(raw).hexdigest(),input=smoke['input_sha256'],initial=start['initial_model_sha256'],device=start['device'],params=start['params_total'],model=cfg['model'],data=cfg['data_sha256'],step=train[-1]['step'],effective_tokens=train[-1]['tokens_seen'])
    print(k,meta['step'],meta['effective_tokens'],val[-1]['step'],val[-1]['loss'])
    points={};h=0
    for t in train:
        h+=t['seconds']/3600
        i=t['step']
        if i==250 or i%500==0 or i==train[-1]['step']:
            w=train[max(0,i-500):i]
            points[i]=dict(model=names[k],step=i,tokens=t['tokens_seen'],train_mean=statistics.mean(v['loss'] for v in w),train_steps=len(w),train_h=h,validation=None,eval_targets=None)
    for v in val:
        points[v['step']].update(validation=v['loss'],eval_targets=v['eval_targets'])
    return meta,points
meta={};curves={}
for k in names:
    meta[k],curves[k]=read(k)
    for key in ['initial','input','params','data']:
        assert meta[k][key]==meta['base'][key]
    assert {**meta[k]['model'],'stride':1}==meta['base']['model']
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
end={k:max(i for i,r in points.items() if r['validation'] is not None) for k,points in curves.items()}
match=min(end.values())
print(stamp,match)
for k in names:
    print(curves[k][match],curves[k][end[k]]['train_h'], 'gap',curves[k][match]['validation']-curves['base'][match]['validation'])
    print('500 step wins',sum(curves[k][i]['validation']>curves['base'][i]['validation'] for i in range(500,match+1,500)))
with (D/'loss.csv').open('w') as out:
    writer=csv.DictWriter(out,fieldnames=list(curves['base'][250]))
    writer.writeheader()
    for v in curves.values():writer.writerows(v.values())
(D/'sources.json').write_text(json.dumps(dict(snapshot_beijing=stamp,common_step=match,runs=meta),indent=2))
ink='#14283F'; muted='#4C6076'
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 904" role="img" font-family="Arial, sans-serif"><title>V7 loss at equal training data and by update time</title><rect width="1160" height="904" fill="white"/>']
def text(x,y,t,sz=18,c=ink,b=500,a='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{sz}" font-weight="{b}" text-anchor="{a}">{escape(t)}</text>')
def line(x,y,u,v,c='#DEE6ED',w=1.3,d=''):
    svg.append(f'<path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d}"/>')
def mark(x,y,k,r=4):
    c=colors[k]
    if k=='base':s=f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
    elif k=='unet2':s=f'<rect x="{x-r}" y="{y-r}" width="{r*2}" height="{r*2}" fill="{c}"/>'
    else:s=f'<path d="M{x} {y-r*1.3}l{r*1.2} {r*2.3}h{-r*2.4}Z" fill="{c}"/>'
    svg.append(s)
text(30,43,'Which V7 model reaches lower loss at the same training budget?',31,ink,700)
text(30,78,'Width 384    /    Seed 42    /    130,944 prediction targets per update    /    Lower is better',19,muted)
for j,k in enumerate(names):
    x=35+192*j;line(x,114,x+40,114,colors[k],3);mark(x+20,114,k,5)
    text(x+51,121,names[k],20,colors[k],700)
line(643,114,686,114,muted,2,'6 5')
text(696,120,f'Last shared validation at step {match:,}',18,muted)
def panel(x,y,title,axis,xt,limits,yt,metric='validation',clock=False,zoom=True):
    w,h=465,218
    text(x-49,y-28,title,22,ink,700)
    X=lambda v:x+w*(v-limits[0])/(limits[1]-limits[0])
    Y=lambda v:y+h*(yt[-1]-v)/(yt[-1]-yt[0])
    for v in yt:
        line(x,Y(v),x+w,Y(v)); text(x-11,Y(v)+6,f'{v:.2f}' if zoom else f'{v:.1f}',17,muted,500,'end')
    for v in xt:
        line(X(v),y,X(v),y+h,'#EDF1F4');text(X(v),y+h+25,str(v),17,muted,500,'middle')
    line(x,y+h,x+w,y+h,'#9AAAba')
    text(x+w/2,y+h+53,axis,18,ink,600,'middle')
    if not clock:
        xp=X(match*130944/1e9);line(xp,y,xp,y+h,muted,1.8,'5 5')
    for k in ['nomix','unet2','base']:
        pts=[]
        for i,r in curves[k].items():
            v=r['train_h'] if clock else r['tokens']/1e9
            if not limits[0]<=v<=limits[1] or r[metric] is None or (metric=='train_mean' and i%500):continue
            assert yt[0]<=r[metric]<=yt[-1],(title,k,v,r[metric])
            pts.append((X(v),Y(r[metric]),i))
        coords=' '.join(f'{u:.2f},{v:.2f}' for u,v,i in pts)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{colors[k]}" stroke-width="{2.6 if zoom else 2.4}" stroke-linejoin="round" stroke-linecap="round"/>')
        for u,v,i in pts:
            if zoom or i%2000==0 or i==match or i==250:mark(u,v,k,3.7 if zoom else 3)
axis='Effective training tokens (billions)'
ticks=[1.6,1.8,2.0,2.2,2.4,2.6,2.8];ylim=[3.30,3.33,3.36,3.39,3.42]
panel(86,193,'A   Validation loss · full trajectory',axis,[0,0.5,1.0,1.5,2.0,2.5,2.8],(0,2.82),[3.2,3.6,4,4.4,4.8,5.2,5.6],zoom=False)
panel(659,193,'B   Validation loss · recent updates',axis,ticks,(1.55,2.82),ylim)
panel(86,543,'C   Training loss · 500-step means',axis,ticks,(1.55,2.82),ylim,'train_mean')
panel(659,543,'D   Validation loss · by training time','Cumulative update time (hours)',[8,9,10,11,12,13],(7.7,13.0),ylim,clock=True)
line(30,838,1130,838)
text(30,863,'Loss is cross-entropy in nats per target. Each validation uses the same 1,047,552 targets. Points show logged evaluations.',17,muted)
text(30,887,'Panel C uses non-overlapping training blocks. Panel D excludes evaluation, data loading and checkpoint saves.',17,muted)
(D/'v7_loss.svg').write_text(''.join(svg)+'</svg>')
