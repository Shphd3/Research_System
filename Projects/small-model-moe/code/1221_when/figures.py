from pathlib import Path
import csv,sys
L,D=map(Path,sys.argv[1:])
def table(file):
    with open(L/(file+'.csv')) as f:return list(csv.DictReader(f))
navy='#14283F';grey='#4C6076';blue='#3657B5';teal='#00796F';orange='#AD471A'
def text(x,y,s,size=18,c=navy,align='start',w=500):
    return f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" text-anchor="{align}" font-weight="{w}">{s}</text>'
def line(x,y,j,k,c='#d9e2eb',w=1):
    return f'<path d="M{x} {y} L{j} {k}" stroke="{c}" stroke-width="{w}"/>'
def figure(name,title,sub,items,lo,hi,ticks,xlabel,note,prec):
    H=174+len(items)*45
    x=lambda val:275+(val-lo)*470/(hi-lo)
    s=f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 915 {H}" font-family="Arial, sans-serif"><title>{title}</title><rect width="915" height="{H}" fill="white"/>'
    s+=text(20,32,title,24,navy,w=700)+text(20,61,sub,17,grey)
    for j in ticks:
        s+=line(x(j),77,x(j),H-92,grey if j==0 else '#d9e2eb',1.6 if j==0 else 1)+text(x(j),H-70,f'{j:.3f}' if prec==5 else f'{j:.2f}',16,grey,'middle')
    for i,(label,r,m,c) in enumerate(items):
        y=98+i*45
        v,a,b=map(float,[r[m],r['lo'],r['hi']])
        assert lo<=a<=v<=b<=hi
        s+=text(20,y+6,label,18,navy,w=600)+line(x(a),y,x(b),y,c,3)
        for z in (a,b):s+=line(x(z),y-6,x(z),y+6,c,2)
        s+=f'<circle cx="{x(v)}" cy="{y}" r="6" fill="{c}"/>'+text(890,y+6,f'{v:.{prec}f}',19,c,'end',700)
    s+=text(510,H-41,xlabel,17,navy,'middle',600)+text(20,H-12,note,16,grey)+'</svg>'
    (D/(name+'.svg')).write_text(s)
p=table('policy')
items=[]
for title,key,c in [('Random allocation','random',grey),('By corpus','domain',grey),('Query direction change','best:',blue),('Within each corpus','within:',teal)]:
    r=next(z for z in p if z['model']=='base' and z['rule'].startswith(key) and z['panel']=='all')
    items.append((title,r,'loss',c))
figure('policy','Which positions should get a fresh L8 read?', 'V7 Base at step 6,000   /   948 held-out documents   /   7,584 fresh reads out of 15,168',items,0,.016,[0,.004,.008,.012,.016],'Excess loss vs. full reading (nats per target, lower is better)','95% document bootstrap intervals. The last rule assigns half of each corpus to fresh reads.',5)
p=table('patch')
items=[]
for model,tag in [('base','V7 Base'),('full30','V6 Mix')]:
    for group,label,c in [('0','New pair',blue),('1','Repeated pair',teal)]:
        r=next(z for z in p if z['model']==model and z['panel']=='all' and z['previous_pair']==group and z['contrast']=='diff')
        items.append((f'{tag}  /  {label}',r,'mean',c))
figure('location','Does changing the weight on the earlier token matter?', 'One earlier occurrence   /   New pair: 3,426 targets   /   Repeated pair: 1,486 targets',items,-.20,.05,[-.2,-.15,-.1,-.05,0,.05],'Loss after restoring the old weight minus neighbor control (nats per target)','95% document bootstrap intervals. Positive values favor the new L8 weight. V6 Mix at step 30,518.',4)
