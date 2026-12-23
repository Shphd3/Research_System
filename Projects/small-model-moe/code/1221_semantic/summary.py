from stats import *
meta=json.loads((O/'meta.json').read_text())
cases=[a+'-'+s for s in ['6000','3000','30518'] for a in (['base','nomix','unet2','full','latest'] if s!='30518' else ['full','latest'])]
lines=[];extra=[];sub=[];out={}
for case in cases:
    d={}
    for t in ['topic','bind','math']:
        for r in csv.reader(open(O/f'{case}_{t}.csv')):
            lines.append(r)
            d[t+'.'+r[2]]=list(map(float,r[3:]))
    x=np.load(O/f'{case}_topic.npz')
    h=np.load(O/f'scores_{case}_topic.npz')
    rows=[p for p in panel if p['task']=='topic']
    y=np.array([p['y'] for p in rows]);fine=np.array([p['fine'] for p in rows]);i=np.arange(len(y))
    def pick(tag):return x[tag][:,:4].argmax(1)
    A,E=pick('A'),pick('E')
    assert (A==y).mean()==d['topic.coarse.native'][0]
    g=i//32
    for label,a,b in [('fixed', 'd_far','d_same'),('novel','d_farnew','d_new')]:
        shift=x[a][:,:4]-x[b][:,:4]
        donor=shift[i,y^1];others=shift[i,y^2]/2+shift[i,y^3]/2
        for name,s in [('vs_rest',donor-others),('vs_recipient',donor-shift[i,y]),('win_change',1.*(pick(a)==(y^1))-(pick(b)==(y^1)))]:
            stat=boot(s[:,None],g if label=='fixed' else g//2)[0]
            extra.append([case,label,name,*stat])
            d['audit.'+label+'.'+name]=stat.tolist()
    top=[]
    for c,n in enumerate(meta[0]):
        mask=y==c
        def count(z):return int(z[mask].sum())
        v=[count(A==y),count(E==y),count((E!=y)&(A==y)),count((E==y)&(A!=y)),count(h['hold8.L7']),count(h['hold8.L8']),count(h['hold4.L7']),count(h['hold4.L8'])]
        sub.append([case,n,*v])
        top.append(v)
    for mode in ['hold4','hold8','hold2']:
        a,b=[h[mode+'.L'+str(z)] for z in (7,8)]
        d[mode+'.flips']=[int(sum((a==0)&(b==1))),int(sum((b==0)&(a==1)))]
    d['wins']=[int(sum(pick(a)==(y^1))) for a in ['d_same','d_far','d_new','d_farnew']]
    d['ex']={tag:[round(float(v),4) for v in x[tag][65,:4]] for tag in ['A','E','B','D','d_same','d_far','rnd_far']}
    d['classes']=top
    print(case, ' '.join(f'{d[m][0]*100:.1f}'+('+' if d[m][1]>0 else '-' if d[m][2]<0 else '?') for m in ['topic.hold4.8-7','topic.hold8.8-7','topic.hold2.8-7','topic.coarse.accgain_E','topic.fine.accgain_E','math.solution.8-7','bind.binding.native','topic.same.8-7','topic.gap.8-7']),round(d['topic.coarse.d_specific'][0],2),[z[0]-z[1] for z in top])
    out[case]=d
for file,header,content in [('results','case task metric mean lo hi',lines),('audit','case supplier contrast mean lo hi',extra),('by_class','case class native skip corrected broken probe8_L7 probe8_L8 probe4_L7 probe4_L8',sub)]:
    with open(L/(file+'.csv'),'w') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(content)
(O/'summary.json').write_text(json.dumps(out))
b=out['base-6000']
print(b['ex'],b['classes'],b['wins'],b['hold8.flips'])
print('example',*[rows[i]['text'] for i in (65,66,74)])
