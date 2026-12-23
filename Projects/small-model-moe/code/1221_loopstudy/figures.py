"""Meeting and report diagrams. All measured values and intervals loaded from the paired data tables."""
from stats import *
from html import escape
import math
l,d=map(Path,sys.argv[1:3])
ink='#14283F';slate='#4C6076';teal='#00796F';blue='#3657B5';orange='#AC4E27';grid='#D8E1EA'
def read(n):
    with open(l/(n+'.csv')) as f:return list(csv.DictReader(f))
def vals(r):return tuple(float(r[k]) for k in ('est','lo','hi'))
class SVG:
    def __init__(self,title,sub,h,w=1080):
        self.out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" font-family="Arial, sans-serif"><title>{escape(title)}</title><rect width="{w}" height="{h}" fill="#fff"/>']
        self.t(28,40,title,29,700)
        self.t(28,71,sub,18,400,slate)
        self.h=h
    def t(self,x,y,z,size=19,w=500,c=ink,a='start'):
        self.out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{c}" text-anchor="{a}">{escape(str(z))}</text>')
    def line(self,x1,y1,x2,y2,c=grid,w=1.5,dash=''):
        self.out.append(f'<path d="M{x1:.3f} {y1:.3f} L{x2:.3f} {y2:.3f}" stroke="{c}" stroke-width="{w}" fill="none" stroke-dasharray="{dash}"/>')
    def box(self,x,y,w,h,c,rx=8,stroke='none'):
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{c}" stroke="{stroke}"/>')
    def mark(self,x,y,c=blue,sq=False,r=7):
        if sq:self.box(x-r,y-r,2*r,2*r,c,1)
        else:self.out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
    def ci(self,fn,y,v,c=blue,sq=False):
        m,lo,hi=v
        a,b=fn(lo),fn(hi)
        self.line(a,y,b,y,c,3)
        for x in (a,b):self.line(x,y-6,x,y+6,c,2)
        self.mark(fn(m),y,c,sq)
    def arrow(self,a,b,c,y,color=slate):
        self.line(a,y,b-5,y,color,2.5)
        self.out.append(f'<path d="M{b} {y} l-10 -6 v12Z" fill="{color}"/>')
        if c:self.t((a+b)/2,y-10,c,16,600,color,'middle')
    def note(self,s):
        self.line(28,self.h-51,1052,self.h-51)
        self.t(28,self.h-20,s,17,400,slate)
    def save(self,name):
        (d/(name+'.svg')).write_text(''.join(self.out)+'</svg>',encoding='utf8')
def role():
    r={(v['case'],v['measure']):vals(v) for v in read('specificity') if v['vs']=='within' and v['part']=='jobs' and v['path']=='A-B'}
    s=SVG('What does rereading change when the question changes?', 'V7, step 15,259    /    Four new occupation pairs    /    Same 1,536 contexts, two questions per context',518)
    s.mark(35,110,blue);s.t(52,116,'Ask about the person',19,600,blue)
    s.mark(313,110,teal,True);s.t(331,116,'Ask about the other subject',19,600,teal)
    s.t(749,116,'Difference within each pair',19,600)
    x=lambda a:186+554*a/.90
    z=lambda a:789+202*a/.4
    for j in range(5):
        xp=x(j*.2);s.line(xp,144,xp,389);s.t(xp,414,'%.1f'%(j*.2),17,500,slate,'middle')
    for j in range(3):
        xp=z(j*.2);s.line(xp,144,xp,389);s.t(xp,414,'%.1f'%(j*.2),17,500,slate,'middle')
    s.line(743,141,743,388,grid,1.6)
    for j,(name,arm) in enumerate([('Base','base'),('NoMix','nomix'),('Unet2','unet2')]):
        case=arm+'-15259';y=184+82*j
        s.t(29,y+7,name,23,700)
        for i,(key,c) in enumerate([('T',blue),('U',teal)]):
            yr=y-16+32*i;v=r[case,key]
            s.ci(x,yr,v,c,i==1)
            s.t(x(v[1])-13,yr+6,f'{v[0]:.3f}',17,700,c,'end')
        v=r[case,'I'];s.ci(z,y,v,ink)
        s.t(1048,y+6,f'{v[0]:.3f}',18,700,ink,'end')
    s.t(425,451,'Change in occupation margin (logits)',19,600,ink,'middle')
    s.t(904,451,'Selectivity gain (logits)',19,600,ink,'middle')
    s.note('Full L8 minus reuse of the L7 read. Whiskers show paired 95% intervals over 48 disjoint clue groups.')
    s.save('role')
def budget():
    r={v['measure']:vals(v) for v in read('confirm_effects') if v['case']=='base-15259' and v['split']=='extra'}
    s=SVG('How should L8 spend half of its history-reading budget?', 'V7 Base, step 15,259    /    2,048 held-out passages    /    32,768 next tokens    /    Lower is better',640)
    x=lambda a:375+564*a/.027
    s.box(20,415,1035,47,'#E7F5F1')
    for j in range(6):
        xp=x(j*.005);s.line(xp,91,xp,469,grid,1.6)
        s.t(xp,497,'%.3f'%(j*.005),17,500,slate,'middle')
    s.line(x(.005),91,x(.005),469,teal,1.9,'5 5')
    choices=[('V','6 heads, V0 read only'),('Random','Random half of positions'),('W16','16 anchors and recent keys'),('Q','Positions by query angle'),('H','4 heads, both reads'),('Light','Positions by fitted risk'),('short0','8 heads, recent 75% of keys'),('F','6 heads, fused read only')]
    for j,(key,name) in enumerate(choices):
        y=109+47*j;v=r[key];c=teal if key=='F' else blue if key in ['Light','short0'] else slate
        s.t(29,y+7,name,20,700 if key=='F' else 500,c)
        s.ci(x,y,v,c,key in ('Light','short0'))
        s.t(1047,y+7,f'{v[0]:.5f}',20,700,c,'end')
    s.t(652,533,'Excess NLL relative to full L8 (nats per token)',19,600,ink,'middle')
    s.t(29,573,'All rows use 50% of the original QK and AV operations. The dashed line marks the 0.005 criterion.',18,400,slate)
    s.note('Paired 95% intervals over 32 batches. Each batch contains 32 web and 32 news passages. Per-token decoding.')
    s.save('budget')
def modules():
    rows=read('actions')
    r={(v['case'],v['measure']):vals(v) for v in rows if v['domain']=='mix' and v['split']=='test'}
    s=SVG('Removing a loop and reusing its read have different effects','V7 Base    /    Same 3,072 passages at both steps    /    49,152 next tokens    /    L9 recomputed',505)
    x=lambda a:362+530*math.log(a/.001,600)
    for j,(c,step) in enumerate([(blue,'6,000'),(teal,'15,259')]):
        s.mark(36+198*j,110,c,bool(j));s.t(55+198*j,116,'Step '+step,19,700,c)
        s.t(961+j*87,116,step,18,700,c,'end')
    for k in [.001,.003,.01,.03,.1,.3,.6]:
        s.line(x(k),140,x(k),380)
        s.t(x(k),403,str(k),17,500,slate,'middle')
    for j,(key,name) in enumerate([('R','Remove shared expert'),('B','Reuse L7 read'),('C','Remove attention update'),('D','Remove all L8 experts'),('E','Skip L8 update')]):
        y=162+49*j;s.t(29,y+7,name,20,600)
        for i,(k,c) in enumerate([('base-6000',blue),('base-15259',teal)]):
            v=r[k,key];s.ci(x,y-9+18*i,v,c,i==1)
            s.t(961+87*i,y+6,f'{v[0]:.4f}',18,700,c,'end')
    s.t(610,438,'Excess NLL vs. complete model (nats per token, log scale)',18,600,ink,'middle')
    s.note('Each point is a separate intervention. Whiskers show 95% paired bootstrap intervals across passage pairs.')
    s.save('modules')
def flow():
    s=SVG('L8 can reuse a read and still run the complete expert block','V7 Base    /    Two value paths share the same key bank    /    Head indices start at zero',525)
    for j,t in enumerate(['L7 read','L8 input by query head','L8 processing']):
        s.t([29,290,834][j],120,t,20,700,slate)
    s.box(28,157,194,71,'#edf2f8')
    s.t(125,183,'Direct read',20,700,ink,'middle');s.t(125,213,'A7 V0',19,600,ink,'middle')
    s.box(28,264,194,71,'#edf2f8')
    s.t(125,290,'Fused read',20,700,ink,'middle');s.t(125,320,'A7 F7',19,600,ink,'middle')
    for i in range(8):
        x=282+60*i
        s.t(x+25,150,str(i),16,600,slate,'middle')
        for j in [0,1]:
            fresh=(j==1 and i in (1,2,3,4,6,7))
            y=165+j*107
            s.box(x,y,50,55,teal if fresh else '#E5EBF8',8)
            s.t(x+25,y+34,'L8' if fresh else 'L7',19,700,'white' if fresh else blue,'middle')
    for y in [192,299]:
        s.arrow(222,275,None,y)
        s.arrow(758,819,None,y)
    s.box(827,157,222,179,'#f5f7fa',10,'#dae2ea')
    s.t(938,190,'Current gates',19,700,ink,'middle')
    s.t(938,222,'and projection',19,700,ink,'middle')
    s.line(858,242,1018,242)
    s.t(938,273,'Residual + MoE',19,700,ink,'middle')
    s.t(938,309,'Run L9',20,700,teal,'middle')
    s.box(28,374,1021,62,'#f4f7fb')
    s.mark(55,404,blue,True);s.t(74,411,'Reuse the L7 head output',19,650,blue)
    s.mark(449,404,teal,True);s.t(467,411,'Recompute with the L8 query and the same K7',19,650,teal)
    s.note('F7 combines V0, V1, V2, V4 and V7. A7 and A8 denote attention weights. Gates and experts remain active.')
    s.save('flow')
role();budget();modules();flow()
def scale():
    def rows(k):return {v['measure']:vals(v) for v in read(k) if v['case']=='base-15259' and v['span']=='short'}
    r=rows('branch_scales');z=rows('matched_effects')
    s=SVG('The two reads turn by similar amounts but differ in write size','V7 Base, step 15,259    /    1,024 held-out segments    /    Same 16,384 next tokens    /    Short prefix',676)
    s.mark(37,111,blue)
    s.t(55,117,'Direct path (V0)',20,600,blue)
    s.mark(289,111,teal,True)
    s.t(308,117,'Fused path (F7)',20,600,teal)
    s.t(565,116,'Perturb only one path. Recompute MoE and L9.',18,500,slate)
    x=lambda u:380+510*u/.18
    y=lambda u:380+510*math.log(u/.00025,120)
    for j in range(4):
        xp=x(j*.05);s.line(xp,145,xp,293);s.t(xp,317,'%.2f'%(j*.05),18,500,slate,'middle')
    for j,(t,k) in enumerate([('Raw read change (1 − cosine)','dir'),('Write change / residual norm','delta')]):
        yr=180+j*75
        s.t(28,yr+7,t,19,600)
        for i,(key,c) in enumerate([('0',blue),('F',teal)]):
            u=r[k+key];w=yr-14+28*i
            s.ci(x,w,u,c,i==1)
            s.t(1044,w+7,f'{u[0]:.5f}',19,700,c,'end')
    s.t(634,347,'Mean change (unitless)',19,600,ink,'middle')
    for j in [.0003,.001,.003,.01,.03]:
        xp=y(j);s.line(xp,369,xp,571);s.t(xp,593,f'{j:g}',18,500,slate,'middle')
    for j,(t,keys) in enumerate([('Remove the full write change',['kl_src8','kl_raw8']),('Remove an equal-sized part',['kl_m0','kl_mF']),('Random direction, same size',['kl_rnd'])]):
        yr=405+j*73
        s.t(28,yr+7,t,19,600)
        for i,key in enumerate(keys):
            v=z[key];w=yr-14+28*i if j<2 else yr;c=[blue,teal][i] if j<2 else orange
            s.ci(y,w,v,c,i==1)
            s.t(1044,w+7,f'{v[0]:.6f}',19,700,c,'end')
    s.t(633,620,'Output KL from the original model (nats, log scale)',19,600,ink,'middle')
    s.note('Each matched perturbation uses the smaller write norm at that token. Paired 95% intervals over 1,024 segments.')
    s.save('scale')
scale()

def carry():
    r={(v['part'],v['effect'],v['measure']):vals(v) for v in read('carry_detail')
       if v['case']=='base-15259' and v['subset']=='all'}
    s=SVG('Which part of a read carries the question?', 'V7 Base, step 15,259    /    1,536 paired prompts per subject    /    Fixed recipient KV and gates',569)
    s.mark(38,111,blue);s.t(56,118,'Occupation questions',19,700,blue)
    s.mark(332,111,teal,True);s.t(351,118,'Other questions',19,700,teal)
    s.t(607,118,'Positive values indicate greater damage.',18,500,slate)
    s.box(18,160,1041,93,'#F3F6FA')
    for col,(key,top,title) in enumerate([('I',.29,'Selectivity drop (logits)'),('loss_increase',.29,'Target NLL increase (nats)')]):
        start=255+411*col
        coord=lambda x:start+277*(x+.10)/(.10+top)
        s.t(start+138,151,title,19,700,ink,'middle')
        for v in [-.1,0,.1,.2]:
            xp=coord(v)
            s.line(xp,163,xp,452,grid if v else slate,1.5 if v else 1.9)
            s.t(xp,476,'%.1f'%v if v else '0',17,500,slate,'middle')
        for j,(act,label) in enumerate([('both','Whole read'),('b','L7 read only'),('d','L8 change only')]):
            y=207+j*98
            if not col:s.t(29,y+7,label,20,700)
            for i,(part,c) in enumerate([('jobs',blue),('things',teal)]):
                yr=y-16+32*i;v=r[part,act,key]
                s.ci(coord,yr,v,c,i==1)
                s.t(start+373,yr+6,f'{v[0]:+.3f}'.replace('-','−'),18,700,c,'end')
    s.t(28,504,'Compare switching the question subject with changing the wording for the same subject.',18,500,slate)
    s.note('Paired 95% intervals over 48 clue groups. Each row is a separate intervention. The two columns use different units.')
    s.save('carry')
carry()

def query():
    r={(v['part'],v['effect']):vals(v) for v in read('carry_detail') if v['case']=='base-15259' and v['subset']=='all' and v['measure']=='I'}
    s=SVG('When does the question change which clue is favored?', 'V7 Base, step 15,259    /    1,536 paired contexts    /    Both queries are tested at L8 with the same recipient KV',493)
    s.mark(38,109,blue);s.t(56,116,'Occupation',19,700,blue)
    s.mark(233,109,teal,True);s.t(252,116,'Other subject',19,700,teal)
    s.t(512,116,'Larger loss indicates stronger question dependence.',18,500,slate)
    x=lambda v:212+571*(v+.1)/.4
    s.t(873,159,'Drop',17,700,slate,'end')
    s.t(1046,159,'95% interval',17,700,slate,'end')
    for j in range(-1,4):
        xp=x(j/10)
        s.line(xp,140,xp,360,grid if j else slate,1.5 if j else 2)
        s.t(xp,385,str(j/10) if j else '0',17,500,slate,'middle')
    for j,(act,label) in enumerate([('old','Use Q7'),('both','Use Q8')]):
        y=199+109*j
        s.t(28,y+7,label,23,700)
        for i,(part,c) in enumerate([('jobs',blue),('things',teal)]):
            yr=y-19+38*i;v=r[part,act];s.ci(x,yr,v,c,i==1)
            s.t(873,yr+6,f'{v[0]:+.3f}'.replace('-','−'),19,700,c,'end')
            s.t(1046,yr+6,f'[{v[1]:.3f}, {v[2]:.3f}]'.replace('-','−'),17,500,c,'end')
    s.t(512,421,'Selectivity drop after a subject change vs. a wording change (logits)',19,600,ink,'middle')
    s.note('Each context has two questions. Paired 95% intervals use 5,000 resamples of the 48 clue groups, not individual prompts.')
    s.save('query')
query()
