import os,sys,csv,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'1222_write_timing'))
import paths as g
from paths import tx,rect,save,arr,blue,red,teal,navy,gray,begin
L=Path(os.environ['SW_LOG']);O=Path(os.environ['SW_OUT'])
def rows(x):return list(csv.DictReader(open(L/(x+'.csv'))))
def text(x,y,t,c=navy,z=20,b=500):tx(x,y,t,c,z,b,'start')
def line(x,y,X,Y,c='#d1dde6',w=1):g.s.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{c}" stroke-width="{w}" fill="none"/>')
def dot(x,y,c,r=7):g.s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def span(x,y,X,c):
    line(x,y,X,y,c,2.4)
    for u in [x,X]:line(u,y-5,u,y+5,c,2)
def top(title,sub,h,id):
    begin(990,h,title,id);text(24,37,title,navy,27,700);text(24,69,sub,gray,19)
def meta(y):text(24,y,'V7 Base · step 61,036 · 384 web articles × 32 next tokens · 95% paired article intervals',gray,18)
def trip(z):return [float(z[k]) for k in ['delta','lo','hi']]
top('How long does each KV bank serve?','The lower rows extend one bank across the next write. All layers still run.',527,'write19')
for name,i,n in [('Init',0,1),('Stage A',1,3),('Stage B',4,3),('Stage C',7,3)]:
    x=24+i*94;rect(x,92,94*n-5,38,'#e7eef4');tx(x+(94*n-5)/2,118,name,navy,20,700)
for i in range(10):
    x=68+94*i;tx(x,161,'L'+str(i),navy,20,700)
    rect(x-44,175,89,40,blue if i in [0,1,2,4,7] else '#deefe9')
    tx(x,202,('Write' if i in [0,1,2,4,7] else 'Reuse'),'white' if i in [0,1,2,4,7] else teal,18,700)
for i,j in [(0,0),(1,1),(2,3),(4,6),(7,9)]:
    x=24+i*94;w=94*(j-i+1)-5;rect(x,223,w,42,'#e2effa');tx(x+w/2,251,'KV'+str(i),blue,20,700)
text(24,308,'Skipped write',navy,19,700);text(621,308,'Extra NLL (nat per target)',navy,19,700)
for v in range(5):
    x=288+106*v;line(x,338,x,469);tx(x,326,str(v),gray,17)
for i,t in enumerate([2,4,7]):
    y=356+49*i
    z=next(row for row in rows('effects') if row['panel']=='main' and row['arm']==f'drop{t}_KF')
    v,l,h=trip(z)
    text(24,y+6,['L2   ·   KV1 to L3','L4   ·   KV2 to L6','L7   ·   KV4 to L9'][i],navy,20)
    rect(288,y-9,106*v,18,'#ebbc9c',3);span(288+l*106,y,288+h*106,red);dot(288+v*106,y,red,5)
    text(756,y+6,f'{v:.3f} [{l:.3f}, {h:.3f}]',red,19,700)
meta(503);save('stages')
top('An older input hurts L7 less than L4 at matched delays','One reader changes. The target writer and all previous value slots stay in place.',499,'age19')
for i,(tag,label) in enumerate([('raw','Earlier normalized input'),('trim','Target mixing on earlier history')]):
    x=85+i*477
    tx(x+184,128,label,navy,21,700)
    for t in [0,.25,.5,.75,1]:
        y=382-t*222;line(x,y,x+350,y);tx(x-12,y+6,f'{t:.2f}',gray,17,400,'end')
    for j in [1,2,3]:tx(x+42+(j-1)*133,408,str(j),navy,19,600)
    for layer,c in [('4',blue),('7',teal)]:
        old=None
        for j in [1,2,3]:
            row=next(z for z in rows('age') if z['panel']=='main' and z['prep']==tag and z['layer']==layer and z['lag']==str(j))
            v,l,h=trip(row);u=x+42+(j-1)*133;y=382-v*222
            if old:line(*old,u,y,c,3)
            spanY=[382-l*222,382-h*222];line(u,spanY[0],u,spanY[1],c,2)
            for a in spanY:line(u-6,a,u+6,a,c,2)
            dot(u,y,c,5);old=(u,y)
            if j==3:text(u+12,y+5,'L'+layer,c,20,700)
tx(495,444,'Input age (layers earlier)',navy,19,600)
tx(494,93,'Extra NLL (nat per target)',gray,18,600)
meta(480);save('age')
top('What still works when key overlap is low?','L9 reads KV7. Shift the first 64 keys by one position, then realign each value path.',467,'pair19')
for i,(label,txt) in enumerate([('Keys  K7','K'),('Direct values  V0','V0'),('Fused values  F7','F7')]):
    y=114+i*35;text(24,y,label,gray,18,600)
    for j,bitmap in enumerate([[0,0,0],[1,0,0],[1,1,0],[1,0,1]]):
        x=256+j*191
        for k in range(3):
            n=(k-bitmap[i])%3
            rect(x+k*43-42,y-21,40,29,['#d6e9fa','#fae1cc','#d4eee8'][n],4)
            tx(x+k*43-22,y,str(n+1),navy,18,600)
for j,t in enumerate(['Intact','Keys shifted','Realign V0','Realign F7']):tx(277+j*191,224,t,navy,19,700)
text(24,266,'Extra NLL',navy,19,700);text(24,290,'(nat per target)',gray,17)
for i in [0,.03,.06,.09]:
    y=368-1220*i;line(208,y,956,y);tx(196,y+6,f'{i:.2f}',gray,17,400,'end')
for j,t in enumerate(['base','wrong-base','fixV0-base','fixF-base']):
    row=next(q for q in rows('align') if q['key']=='K7' and q['panel']=='main' and q['group']=='low' and q['metric']=='nll' and q['comparison']==t)
    v,l,h=[float(row[k]) for k in ['estimate','lo','hi']]
    x=277+j*191;y=368-v*1220;c=teal if j in (0,3) else red
    line(x,368,x,y,c,4);line(x,368-l*1220,x,368-h*1220,c,2)
    for k in (l,h):line(x-8,368-k*1220,x+8,368-k*1220,c,2)
    dot(x,y,c);tx(x,402,'0' if not j else f'{v:+.5f}',c,20,700)
text(24,443,'V7 Base · lowest K7 / K9* overlap quartile · 96 articles × 32 targets · 95% paired intervals',gray,18)
save('pairs')
