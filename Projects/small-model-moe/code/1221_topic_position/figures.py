from pathlib import Path
from html import escape
import csv
L=Path('research/small-model-moe/main/explore/1221_topic_position')
D=Path('daily_research_reports/1221/topic_position')
blue='#2451a6';green='#007767';orange='#aa4318';grey='#52667d';black='#142942'
def read(p):return list(csv.DictReader(open(p)))
def text(x,y,s,size=20,c=black,b=400,anchor='start'):
    out.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{b}" text-anchor="{anchor}">{escape(s)}</text>')
def line(x,y,a,b,c='#dde5eb',sw=1.5):
    out.append(f'<path d="M{x},{y} L{a},{b}" stroke="{c}" stroke-width="{sw}"/>')
def rect(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{c}"/>')
def start(t,sub,h):
    global out
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {h}" font-family="Arial, Helvetica, sans-serif" role="img" aria-label="{escape(t)}"><rect width="1040" height="{h}" fill="white"/>']
    text(25,37,t,27,black,700);text(25,68,sub,18,grey)
def save(name): (D/(name+'.svg')).write_text('\n'.join(out+['</svg>']))
def dot(x,y,c,shape=0):
    if shape:out.append(f'<rect x="{x-6}" y="{y-6}" width="12" height="12" fill="{c}"/>')
    else:out.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{c}"/>')
def bars(x,y,r,c,shape=0):
    a,b,m=[x(float(r[k])) for k in ['lo','hi','mean']]
    line(a,y,b,y,c,3)
    for xx in [a,b]:line(xx,y-7,xx,y+7,c,2)
    dot(m,y,c,shape)
def plot():
    start('Do nearby tokens share more value content across loops?', 'Six-loop model   /   XSum   /   512 documents per cohort   /   3 seeds, 8 heads each',443)
    h=read(L/'h1_recheck.csv')
    x=lambda z:175+z*180
    for v in [0,1,2,3]:
        line(x(v),108,x(v),349,'#b4c3d1' if v==0 else '#e3e9ef')
        text(x(v),371,str(v),17,grey,400,'middle')
    text(25,99,'Loop',17,grey,600)
    for i,name in enumerate(['Batch 1','Batch 2']):
        c=[blue,green][i];dot(806+i*113,94,c,i)
        text(820+i*113,100,name,17,c,600)
    for t in range(1,7):
        y=125+(t-1)*41
        text(44,y+6,str(t),19,black,600,'middle')
        for i,group in enumerate(['value_test','kv_policy']):
            r=next(r for r in h if r['batch']==group and int(r['loop'])==t)
            c=[blue,green][i];bars(x,y-7+14*i,r,c,i)
            text(848+i*113,y+6,f"{float(r['mean']):.2f}",19,c,600,'middle')
    text(445,397,'Excess local energy (% of total V energy)',19,black,600,'middle')
    text(25,428,'Contiguous minus interleaved blocks   /   95% intervals by document',17,grey)
    save('local')
    start('Does the deep mean belong with its original block?', 'V6 Mix   /   Step 30,518   /   256 DCLM documents   /   4,096 next-token targets   /   Fixed estimated K',423)
    a=read(L.parent/'1221_link/locality.csv')
    x=lambda u:265+u*1470
    for t in range(5):
        line(x(t/10),96,x(t/10),321);text(x(t/10),346,f'{t/10:.1f}',17,grey,400,'middle')
    text(955,98,'Mean',17,grey,600,'middle')
    for i,(k,label,c) in enumerate([('S','L4 estimate only',grey),('F1','One global mean',blue),('F4','Four aligned means',green),('moveF4','Four shifted means',orange),('F128','All 128 values',blue)]):
        y=121+i*45
        v=next(r for r in a if r['arm']=='full' and r['contrast']==k)
        text(25,y+7,label,20,c,600);bars(x,y,v,c)
        text(955,y+7,f"{float(v['mean']):.4f}",20,c,700,'middle')
    text(559,373,'Excess loss relative to the original model (nat/token)',19,black,600,'middle')
    text(25,408,'Lower is better   /   95% intervals by document   /   Shifted minus aligned: +0.0776 [0.0647, 0.0910]',17,grey)
    save('align')
    start('Which matters more for the topic choice?', 'V6 Mix   /   Step 30,518   /   512 prompts   /   Estimated K and within-block deviations   /   Matched shift norms',425)
    a=read(L/'summary.csv')
    x=lambda u:337+(u-.4)*1660
    for v in [.4,.5,.6,.7]:
        line(x(v),116,x(v),306);text(x(v),330,f'{v*100:.0f}',17,grey,400,'middle')
    for xx,s in [(23,'Donor topic'),(180,'Source slot'),(890,'Correct')]:text(xx,100,s,17,grey,600)
    for i,(k,label,slot,c) in enumerate([('near_same','Same','Same',green),('near_away','Same','Different',green),('other_same','Different','Same',orange),('other_away','Different','Different',orange)]):
        y=140+i*48
        v=next(r for r in a if r['arm']=='full' and r['condition']=='est_equal_'+k and r['metric']=='acc')
        text(23,y+6,label,21,c,600)
        text(180,y+6,slot,20,grey,500)
        bars(x,y,v,c,i>=2);text(890,y+7,f"{round(float(v['mean'])*512)} / 512",21,c,700)
    text(600,356,'Four-choice accuracy (%)',19,black,600,'middle')
    text(23,388,'Same topic in a different slot vs. different topic in the same slot: +15.6 percentage points.',19,black,600)
    text(23,414,'Paired 95% interval: +12.5 to +19.1 points   /   16 cue groups   /   Fixed destination slot',17,grey)
    save('topic')
if __name__=='__main__':plot()
