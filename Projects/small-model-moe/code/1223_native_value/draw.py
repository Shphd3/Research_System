"""Render the two English meeting figures from configurations and paired outputs."""
from pathlib import Path
import json,csv,html
root=Path(__file__).resolve().parents[4]
out=root/'daily_research_reports/1223/meeting_report/native_value'
raw=Path('/data/250010109/MoE_Router/experiments')
stats=root/'research/small-model-moe/main/explore/1223_native_value'
data=list(csv.DictReader((stats/'overview.csv').open()))
navy='#132D43';slate='#496177';rule='#D5E0E8';teal='#00756A';blue='#354FA7';muted='#F2F6F9'
def text(x,y,s,size=19,c=navy,w=500,align='start'):
 a.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{align}">{html.escape(s)}</text>')
def line(x,y,r,s,c=rule,w=1.3):
 a.append(f'<line x1="{x}" y1="{y}" x2="{r}" y2="{s}" stroke="{c}" stroke-width="{w}"/>')
def box(x,y,w,h,c,r=0):
 a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def begin(title,desc,H):
 global a
 a=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" width="1080" height="{H}" viewBox="0 0 1080 {H}"><title>{html.escape(title)}</title><desc>{html.escape(desc)}</desc><g font-family="Arial,Liberation Sans,sans-serif" font-variant-numeric="tabular-nums">']
 box(0,0,1080,H,'white')
 text(26,40,title,29,navy,700)
 text(26,70,desc,18,slate)
def save(name):
 (out/(name+'.svg')).write_text('\n'.join(a+['</g></svg>']))
def config(path):
 return json.loads((raw/path/'config.json').read_text())['model']
base=config('1220_pair/d384/run_base');full=config('1222_v7full/run_full')
assert base['kv_refresh_loops']==[1,2,4,7] and full['kv_refresh_loops']==list(range(1,10))
assert base['body_layer_map']==full['body_layer_map']==[0,0,0,1,1,1,2,2,2]
begin('Which layer reads each fused value?', 'Both tests use V7-Full. Each reader keeps its own query, key and direct V0 path.',619)
box(20,91,1040,45,muted,6)
for x,k,col in [(34,'Stage',slate),(116,'Layer',slate),(206,'V7-Base',navy),(506,'V7-Full',navy),(744,'New · Native',teal),(898,'Prior · Later',blue)]:
 text(x,120,k,19,col,700)
for i in range(10):
 y=163+39*i+((i+2)//3)*7
 if i in (1,4,7):line(24,y-25,1055,y-25)
 if i in (2,5,8):
  text(55,y,'ABC'[(i-2)//3],21,slate,700,'middle')
  box(734,y-25,136,34,'#DEF4EF',6);text(802,y-1,f'L{i} reads F{i}',18,teal,700,'middle')
 if i in (3,6,9):
  box(887,y-25,149,34,'#E8EEFD',6);text(961,y-1,f'L{i} reads F{i-1}',18,blue,700,'middle')
 text(138,y,f'L{i}',19,navy,700,'middle')
 for x,cfg in [(206,base),(506,full)]:
  slots=[0]+[j for j in cfg['kv_refresh_loops'] if j<=i]
  if not i:text(x,y,'V0',18);continue
  if i!=slots[-1]:
   text(x,y,'F'+str(slots[-1])+'   reused',18,slate);continue
  vs=', '.join('V'+str(j) for j in slots) if (len(slots)<4 or x==206) else f'V0 … V{i}'
  text(x,y,'F'+str(i),19,navy,700);text(x+39,y,'('+vs+')',17,slate)
for x in (185,484,715,878):line(x,97,x,552)
line(24,561,1057,561)
text(28,594,'Example',18,navy,700);text(123,594,'F5 is formed at L5. The native test changes its use at L5. The prior test gives F5 to L6 in place of F6.',18,slate)
save('01_readers')
begin('What changes when the same value is read one layer later?', 'V7-Full   /   Step 6,000   /   512 web documents × 32 targets   /   Units: 0.001 nat per target',554)
text(30,114,'Reader',19,navy,700)
text(357,114,'Full change · NLL increase',19,navy,700,'middle')
text(780,114,'Matched change · History minus new V',19,navy,700,'middle')
line(216,125,496,125);line(520,125,1050,125)
text(286,151,'Replace new V',17,slate,600,'middle');text(435,151,'Reset weights',17,slate,600,'middle')
text(544,151,'Replacement hurts more',16,slate,600);text(944,151,'Reset hurts more',16,slate,600,'end')
f=lambda x: 545+395*(x+8)/22
box(21,252,1036,94,'#F0F5F8',6)
for k in [-8,-4,0,4,8,12]:
 t=f(k); line(t,166,t,446,slate if k==0 else rule,1.9 if k==0 else 1)
 text(t,470,str(k).replace('-','−'),16,slate,500,'middle')
for i,t in enumerate([2,3,5,6,8,9]):
 y=193+45*i+6*(i//2)
 d={r['scale']:r for r in data if int(r['step'])==6000 and int(r['reader'])==t}
 r=d['raw'];m=d['matched']
 col=teal if t%3==2 else blue
 text(32,y,f'L{t} reads F'+r['fusion'],18,col,700)
 text(166,y,'New' if t%3==2 else 'Prior',15,col,600)
 for j,key in enumerate(['replace_new','restore_history']):
  v=float(r[key])*1000
  text(285+148*j,y,f'{v:.2f}'.replace('-','−'),19,navy,600,'middle')
 v,l,h=[float(m[k])*1000 for k in ['D','lo9833','hi9833']]
 assert -8<l<h<14
 line(f(l),y-6,f(h),y-6,col,3)
 for xx in [f(l),f(h)]: line(xx,y-12,xx,y,col,1.8)
 if t%3==2:a.append(f'<circle cx="{f(v)}" cy="{y-6}" r="6.3" fill="{col}"/>')
 else:box(f(v)-6,y-12,12,12,col,1)
 text(1044,y,f'{v:+.2f}'.replace('-','−'),19,col,700,'end')
line(510,93,510,450);line(24,480,1055,480)
text(26,505,'Left: each loss increase is relative to the intact fusion at that reader. Right: changes are matched per position and head.',16,slate)
text(26,531,'Intervals use 5,000 paired document resamples (98.33% per contrast). Zero means equal loss increases.',16,slate)
save('02_effects')

