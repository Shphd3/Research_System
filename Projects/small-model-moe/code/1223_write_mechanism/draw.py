import math,os,csv
from pathlib import Path
from html import escape
L=Path(os.environ['WL']);D=Path(os.environ['WD']);O=Path(os.environ['WO'])
def tab(f):return list(csv.DictReader(open(L/f)))
p={(r['panel'],r['metric']):r for r in tab('paired.csv')}
def point(r):return tuple(float(r[x]) for x in ['mean','lo','hi'])
def a(k,panel='fresh',case='full-1000'):return point(p[panel,case+'_'+k])
blue='#1464A5';teal='#00786A';rust='#B34524';ink='#142E41';muted='#445E70';grid='#D3E1E8';light='#F1F6FA'
def begin(title,sub,h=480):
    global svg
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {h}" role="img"><title>{escape(title)}</title><rect width="1080" height="{h}" fill="#fff"/>']
    txt(34,41,title,28,ink,'start',700);txt(34,75,sub,18,muted)
def txt(x,y,text,size=18,col=ink,align='start',weight=400):
    svg.append(f'<text x="{x}" y="{y}" fill="{col}" text-anchor="{align}" style="font-family:Lexend,Arial,sans-serif;font-size:{size}px;font-weight:{weight}">{escape(str(text))}</text>')
def line(x,y,v,w,c=grid,t=1.4):
    svg.append(f'<path d="M{x},{y} L{v},{w}" fill="none" stroke="{c}" stroke-width="{t}"/>')
def dot(x,y,c,r=6):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="#fff" stroke-width="1.5"/>')
def rect(x,y,w,h,c=light):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="4"/>')
def save(file): (D/(file+'.svg')).write_text(''.join(svg)+'</svg>\n')
def vbar(x,lo,hi,c):
    line(x,lo,x,hi,c,2.5);line(x-6,lo,x+6,lo,c,2);line(x-6,hi,x+6,hi,c,2)
def stages():
    begin('What happens when each layer reads the preceding KV?', 'V7-Full   /   Step 1,000   /   256 new web documents × 32 targets   /   95% document bootstrap intervals',528)
    txt(34,106,'Increase in NLL (nat/target, log scale)',16,muted,'start',400)
    Y=lambda v:148+252*math.log(.6/v)/math.log(120)
    for v in [.005,.01,.02,.05,.1,.2,.5]:
        yy=Y(v);line(111,yy,1040,yy);txt(98,yy+6,f'{v:g}',17,muted,'end')
    for j,col in enumerate((blue,teal,rust)):
        z=107+j*316
        txt(z+150,134,'Stage '+'ABC'[j],20,col,'middle',600)
        if j:line(z-7,144,z-7,449,grid,2)
        xy=[]
        for i in range(3):
            t=3*j+i+1;x=z+50+i*100
            v,l,h=a(f'{t}_dn_KF');y=Y(v)
            if xy:line(*xy[-1],x,y,col,2.2)
            xy.append((x,y))
            vbar(x,Y(l),Y(h),col);dot(x,y,col,7)
            txt(x+18 if i==1 else (x if i==2 else x-30),Y(h)-12 if i!=0 else Y(l)+32,f'{v:.4f}',17,ink,'middle',600)
            txt(x,435,f'L{t}',19,col,'middle',600)
    txt(573,470,'Receiving layer',18,ink,'middle',600)
    txt(34,508,'One reader at a time. The first reader in each stage also crosses a projection boundary.',17,muted)
    save('stage')
def horiz(name,title,sub,rows,xmin,xmax,ticks,unit,foot,left=280,fmt='.4f',h=468):
    begin(title,sub,h)
    right=917;top=110;bot=h-114
    X=lambda z:left+(right-left)*(z-xmin)/(xmax-xmin)
    gap=(bot-top)/len(rows)
    for t in ticks:
        x=X(t);line(x,top-5,x,bot,muted if abs(t)<1e-10 else grid,1.8 if not t else 1.1)
        txt(x,bot+23,f'{t:g}',17,muted,'middle')
    for i,(label,stat,col) in enumerate(rows):
        v,lo,hi=stat;y=top+(i+.5)*gap
        assert xmin<=lo<=v<=hi<=xmax,(name,stat)
        txt(left-20,y+6,label,18,ink,'end')
        line(X(lo),y,X(hi),y,col,3)
        for x in [X(lo),X(hi)]:line(x,y-7,x,y+7,col,2)
        dot(X(v),y,col,7)
        txt(1034,y+7,format(v,fmt),19,col,'end',600)
    txt((left+right)/2,bot+58,unit,18,ink,'middle',600);txt(32,h-18,foot,16,muted)
    save(name)
def params():
    rows=[(f'L{i}    '+name,a(f'{i}_dn_old{key}'),col) for i in [4,7] for key,name,col in [('U','Old input, new projection',teal),('P','New input, old projection',rust),('UP','Old input, old projection',blue)]]
    horiz('projection','Does the new stage need new inputs or new projections?', 'V7-Full   /   Step 1,000   /   256 new web documents × 32 targets   /   95% document bootstrap intervals',rows,0,.30,[0,.05,.1,.15,.2,.25,.3],'Increase in NLL (nat/target)','The current query, fusion weights and historical values stay fixed. New input with new projection is the zero baseline.',left=355,h=485)
def adjacent():
    rows=[(f'L{t}   reads L{s}',a(f'{t}_dn_'+('firstKF' if lag==2 else 'KF')),teal if lag==1 else rust) for t in [3,6,9] for lag in [1,2] for s in [t-lag]]
    horiz('distance','Can the last reader rely on the first write?', 'V7-Full   /   Step 1,000   /   256 new web documents × 32 targets   /   95% document bootstrap intervals',rows,0,.15,[0,.03,.06,.09,.12,.15],'Increase in NLL (nat/target)','Only the final reader changes. Historical value slots and the other two readers in the stage stay intact.',left=243)
def bars3(name,title,sub,panels,foot):
    begin(title,sub,460)
    for j,(lab,unit,top,groups) in enumerate(panels):
        z=37+348*j;lo=z+52
        txt(z+150,121,lab,20,ink,'middle',600)
        txt(z+150,148,unit,16,muted,'middle')
        y=lambda v:355-v/top*169
        for v in [0,top*.5,top]:
            line(lo,y(v),z+301,y(v));txt(lo-7,y(v)+5,f'{v:g}',15,muted,'end')
        for i,(label,stat,col) in enumerate(groups):
            v,l,h=stat;assert l>0 and h<top*1.06,(v,l,h,top)
            x=lo+63+121*i
            rect(x-34,y(v),68,355-y(v),col);vbar(x,y(l),y(h),ink)
            txt(x,y(h)-12,f'{v:.4f}',17,ink,'middle',600)
            txt(x,385,label,19,col,'middle',600)
    txt(32,434,foot,16,muted)
    save(name)
def part():
    b=[('Previous F','dn_F'),('New value only','dn_insert'),('History reweighting only','dn_reweight')]
    rows=[(f'L{i}    '+name,a(f'{i}_'+key),color) for i in [5,9] for (name,key),color in zip(b,[blue,teal,rust])]
    horiz('parts','What does updating the fused value accomplish?', 'V7-Full   /   Step 1,000   /   256 new web documents × 32 targets   /   95% document bootstrap intervals',rows,-.005,.115,[0,.02,.04,.06,.08,.1],'Increase in NLL (nat/target)','Each intervention preserves the native key. The two vector updates add exactly, but the NLL changes need not add.',left=346)
if __name__=='__main__':stages();params();adjacent();part()
