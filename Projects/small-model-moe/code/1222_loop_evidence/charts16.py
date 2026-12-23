"""Draw the H16 screen figures directly from the audited CSV tables. Run after env.sh, then paperdraw.py screen."""
from pathlib import Path
import os,csv,math,statistics,html,json
from functools import lru_cache
import numpy as np
D=Path(os.environ['EV_REPORT']);L=Path(os.environ['EV_LOG'])
def rows(path):
    with open(path) as f:return list(csv.DictReader(f))
def data(name):return rows(L/(name+'.csv'))
@lru_cache(maxsize=None)
def table(full):
    return {x['metric']:x for x in data(full)}
def rec(file,k,case='base-15259'):return table(case+'_'+file)[k]
def metric(file,k,case='base-15259',factor=1):
    r=rec(file,k,case)
    return tuple(float(r[s])*factor for s in ['est','lo','hi'])
def number(x,nd=3):
    t=f'{x:.{nd}f}'
    return t.replace('-','−')
def ci(file,k,case='base-15259',nd=4,factor=1):
    a,b,c=metric(file,k,case,factor)
    return f'{number(a,nd)} [{number(b,nd)}, {number(c,nd)}]'
I='#14283F';S='#4C6076';B='#3657B5';T='#00796F';O='#9B5105';P='#660D36'
L1='#CBD7E2';PALE='#F1F5F8';LT='#E3F5F0';LB='#E9EFFE';LO='#FFF3DA';W='white'
names={}
def esc(x):return html.escape(str(x))
class Draw:
    def __init__(self,name,h,title,subtitle,info=''):
        self.s=[];self.name=name;self.h=h;self.title=title
        names[name]=title
        self.add(f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{h}" viewBox="0 0 1080 {h}" role="img" aria-labelledby="{name}-title {name}-desc" font-family="Arial, Liberation Sans, sans-serif" style="font-variant-numeric:tabular-nums">')
        self.add(f'<title id="{name}-title">{esc(title)}</title><desc id="{name}-desc">{esc(subtitle+" "+info)}</desc>')
        self.add('<defs>')
        for col in [I,B,T,S,O]:
            self.add(f'<marker id="{name}-{col[1:]}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 Z" fill="{col}"/></marker>')
        self.add('</defs>')
        self.rect(0,0,1080,h,W,rad=0)
        self.rect(32,24,7,27,T,rad=2)
        self.text(54,46,title,28,I,'start',700)
        self.text(33,79,subtitle,18,S)
        self.line(32,98,1048,98,L1,1)
    def add(self,s):self.s.append(s)
    def text(self,x,y,label,size=18,color=I,anchor='start',weight=400,extra=''):
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" {extra}>{esc(label)}</text>')
    def rect(self,x,y,w,h,fill=PALE,stroke='none',rad=8,sw=1.5):
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rad}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def line(self,x,y,X,Y,col=L1,width=1.5,dash='',arr=False):
        self.path(f'M{x:.2f},{y:.2f} L{X:.2f},{Y:.2f}',col,width,dash,arr)
    def path(self,d,col=I,width=2,dash='',arr=False):
        tip=f' marker-end="url(#{self.name}-{col[1:]})"' if arr else ''
        self.add(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash or "none"}"{tip}/>')
    def dot(self,x,y,r,col,square=False):
        if square:self.rect(x-r,y-r,2*r,2*r,col,W,1,1)
        else:self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{col}" stroke="white" stroke-width="1.2"/>')
    def label(self,x,y,w,h,text,col=B,fill=LB,size=19):
        self.rect(x,y,w,h,fill,col,7,1.35)
        self.text(x+w/2,y+h/2+.34*size,text,size,col,'middle',650)
    def arrow(self,x,y,X,Y,col=S,dash=''):self.line(x,y,X,Y,col,2,dash,True)
    def barci(self,x,axis,val,col,sq=False):
        a,b,c=val;lo,hi=axis(b),axis(c)
        self.line(lo,x,hi,x,col,2.7);self.line(lo,x-6,lo,x+6,col,2);self.line(hi,x-6,hi,x+6,col,2)
        self.dot(axis(a),x,6.5,col,sq)
    def axis(self,x0,x1,y0,y1,domain,ticks,fmt,label,fs=17):
        a,b=domain
        f=lambda v:x0+(v-a)/(b-a)*(x1-x0)
        for t in ticks:
            self.line(f(t),y0,f(t),y1,S if t==0 else L1,1.5 if t==0 else 1)
            self.text(f(t),y1+25,fmt(t),fs,S,'middle')
        self.line(x0,y1,x1,y1,S,1.15)
        self.text((x0+x1)/2,y1+54,label,18,I,'middle',600)
        return f
    def note(self,s):
        self.line(32,self.h-54,1048,self.h-54,L1,1.2)
        self.text(33,self.h-21,s,17,S)
    def save(self):
        self.add('</svg>')
        (D/(self.name+'.svg')).write_text('\n'.join(self.s))
def model():
    d=Draw('model',764,'One token across ten transformer steps','V7 Base  ·  d = 384  ·  8 query heads, 4 key/value heads  ·  128 channels per head',
           'Only L0, L1, L2, L4 and L7 write new keys and values. The last three steps read one memory.')
    for i,w,n,c,f in [(0,1,'Input',S,PALE),(1,3,'Stage A',B,LB),(4,3,'Stage B',T,LT),(7,3,'Stage C',B,LB)]:
        d.label(187+86*i,120,86*w-6,38,n,c,f,18)
    labels=['Step','Memory action','Key source','Value source','Visible tokens']
    for j,label in enumerate(labels):d.text(34,197+j*44,label,18,I if j<2 else S,'start',600 if j<2 else 400)
    for t in range(10):
        i=max(j for j in [0,1,2,4,7] if j<=t);x=227+86*t
        d.text(x,197,'L'+str(t),21,I,'middle',700)
        d.rect(x-38,213,76,40,B if t==i else PALE,rad=5)
        d.text(x,240,'Write' if t==i else 'Reuse',18,W if t==i else S,'middle',600)
        d.text(x,285,f'K{i}',19,B,'middle',650)
        d.text(x,329,f'F{i}' if t else 'V0',19,T,'middle',650)
        d.text(x,373,'All' if t in (4,7,9) else '256',18,I,'middle')
    for i,l in [(2,3),(4,6),(7,9)]:
        d.path(f'M{227+86*i} 385 v10 H{227+86*l} v-10',T,2)
    d.line(32,415,1048,415,L1,1)
    d.text(32,451,'The last write at one token position',22,I,'start',700)
    d.text(648,451,'A read at a later position',22,I,'start',700)
    for j,t in enumerate([0,1,2,4,7]):
        x=32+j*117
        d.label(x,478,83,42,'V'+str(t),T,LT)
        d.arrow(x+41.5,520,x+41.5,556,T)
    d.label(32,558,551,51,'Weighted sum across five value sources',T,LT)
    d.arrow(308,609,308,637,T)
    d.label(238,639,140,42,'F7',T,LT)
    d.path('M378 660 H644',T,2.2,'',True)
    d.label(649,482,174,54,'Current Q',B,LB)
    d.label(865,482,178,54,'Stored K7',B,LB)
    d.path('M736 536 V555 H845 V573',B,2,'',True)
    d.path('M953 536 V555 H845',B,2)
    d.label(649,575,394,49,'Weights over visible positions',B,LB)
    d.arrow(738,624,738,639,T);d.arrow(950,624,950,639,T)
    d.label(648,641,181,42,'Read F7',T,LT)
    d.label(862,641,182,42,'Read V0',T,LT)
    d.note('All = all causal positions. Each body step also reads V0. Step L0 uses a separate attention module.')
    d.save()
def unroll():
    d=Draw('unroll',844,'Shared memory, different updates','V7 Base  ·  Last stage  ·  The attention and expert inputs have separate history mixers.',
           'L7 writes the last key and fused value. All three steps apply fresh queries, gates and expert updates.')
    d.label(34,120,225,55,'Earlier states',S,PALE)
    d.label(300,120,216,55,'L7 adds K7, F7',B,LB)
    d.arrow(259,147,299,147)
    d.label(566,120,476,55,'K7, V0 and F7 at each token',T,LT)
    d.arrow(516,147,566,147,T)
    d.path('M805 175 V196 H197 V222',T,2.3,'',True)
    for x in [540,883]:d.path(f'M805 196 H{x} V222',T,2.3,'',True)
    for j in range(3):
        x=35+j*343;xc=x+162
        d.rect(x,226,324,443,PALE,L1,9)
        d.text(x+16,258,f'L{j+7}',23,B,'start',700)
        d.text(x+304,258,'Local · 256' if j==1 else 'Global',18,S,'end')
        d.text(xc,297,f'Input x{6+j} + attention TokMix',18,I,'middle',600)
        d.arrow(xc,309,xc,327)
        d.label(x+18,331,288,45,f'Q{7+j} × K7 → position weights',B,LB,18)
        for u,lab in [(18,'Read V0'),(174,'Read F7')]:
            d.arrow(x+u+66,376,x+u+66,396,T)
            d.label(x+u,398,132,43,lab,T,LT,18)
        d.path(f'M{x+84} 441 V459 H{xc} V473',T,2,'',True)
        d.path(f'M{x+240} 441 V459 H{xc}',T,2)
        d.label(x+18,476,288,43,'Gate, project and add',B,LB,18)
        d.arrow(xc,519,xc,541)
        d.text(xc,561,'Add expert-side TokMix',18,I,'middle',600)
        d.arrow(xc,572,xc,585)
        d.label(x+18,589,288,46,'Shared + 3 routed experts',B,LB,18)
        d.text(xc,659,f'Residual state x{7+j}',18,I,'middle',650)
        if j<2:d.path(f'M{x+261} 653 H{x+329} V290 H{x+352}',S,2,'',True)
    for x in [35,378]:d.arrow(x+329,290,x+362,290)
    d.path('M883 669 V699',B,2.3,'',True)
    d.label(669,703,374,54,'RMSNorm → vocabulary logits',B,LB)
    d.text(34,719,'State history is local to the query position.',19,I,'start',600)
    d.text(34,748,'Each completed step appends its normalized state.',18,S)
    d.note('Query gates and scales vary by step. Stage C shares projection weights and a shared expert.')
    d.save()


def paths():
    d=Draw('paths',584,'What is lost when L8 changes?','V7 Base  ·  Step 15,259  ·  1,024 web documents  ·  32,768 next-token targets  ·  L9 recomputes',
        'The comparison crosses attention readout reuse with removal of the expert update, then skips the entire step.')
    for x,label in [(34,'L8 operation'),(294,'Read'),(398,'Experts')]:
        d.text(x,145,label,18,S,'start',650)
    d.text(994,145,'Mean',18,S,'middle',650)
    m=d.axis(516,936,162,442,(0,.52),[0,.1,.2,.3,.4,.5],lambda q:f'{q:.1f}','Excess NLL (nat per target)')
    sets=[('Complete step','New','On'),('Reuse both reads','L7','On'),('Remove experts','New','Off'),('Apply both changes','L7','Off'),('Skip entire step','—','—')]
    for index,(title,r,e) in enumerate(sets):
        y=188+index*57
        k='ABCDE'[index]
        col=[T,B,B,S,O][index]
        d.rect(33,y-18,36,36,col,rad=6)
        d.text(51,y+7,k,20,W,'middle',700)
        d.text(83,y+6,title,18,I,'start',600)
        for x,s in [(317,r),(426,e)]:d.text(x,y+6,s,18,S,'middle',500)
        item=metric('bridge_web','loss_'+k)
        d.line(m(0),y,m(max(0,item[0])),y,col,3)
        d.barci(y,m,item,col)
        d.text(1041,y+6,number(item[0],5) if index else '0.00000',18,col,'end',650)
    d.note('A is the reference. Whiskers show paired 95% bootstrap intervals over documents. Lower is better.')
    d.save()
def storage():
    d=Draw('storage',738,'Can the model read F7 without storing a separate copy?','V7 Base  ·  d = 384  ·  Step 15,259  ·  Paired 95% bootstrap intervals over web documents',
           'The upper panel replaces the first 128 positions. The lower panel replaces every past position.')
    d.text(33,135,'First 128 positions',21,I,'start',700)
    d.text(1045,135,'1,024 documents  ·  32,768 targets',18,S,'end')
    axis=d.axis(354,899,159,365,(-.0006,.015),[0,.003,.006,.009,.012,.015],lambda t:number(t,3),'Excess NLL (nat per target)')
    for i,(k,name) in enumerate([('joint','Head-wise linear fit'),('crossall','Joint four-head linear fit'),('two','V0 and V7 only'),('solve','Structure-based recovery')]):
        col=[S,B,S,T][i];y=183+49*i
        d.text(34,y+6,name,19,I,'start',550)
        u=metric('struct_challenge','loss_'+k)
        d.barci(y,axis,u,col)
        d.text(1040,y+6,number(u[0],6),19,col,'end',650)
    d.line(32,435,1048,435,L1,1)
    d.text(33,473,'All past positions',21,I,'start',700)
    d.text(1045,473,'New documents  ·  Final 32 targets per document',18,S,'end')
    axis=d.axis(354,899,500,602,(-.00055,.0011),[-.0005,0,.0005,.001],lambda t:number(t,4),'Excess NLL (nat per target)')
    d.line(axis(.001),493,axis(.001),600,O,2.6,'5 4')
    for i,(k,name) in enumerate([('fresh','160 inputs  ·  1,024 documents'),('maxctx','1,024 inputs  ·  256 documents')]):
        y=522+i*51
        d.text(34,y+6,name,18,I,'start',550)
        item=metric('live_'+k,'loss_solve')
        d.barci(y,axis,item,T)
        d.text(1040,y+6,number(item[0],6),19,T,'end',650)
    d.note('Lower is better. The lower panel enlarges the scale. The dashed line is the prespecified mean loss limit.')
    d.save()
def rank():
    d=Draw('rank',594,'How much of the residual does a small basis preserve?','V7 Base  ·  1,024 web documents  ·  32,768 targets  ·  Basis learned on 512 separate documents',
           'The 16-channel basis retains under half the remaining signal and recovers under half the loss gap.')
    keyset=[('Denergy_D','Readout energy',B),('recovered_D','NLL gap recovered',T)]
    for i,(key,label,col) in enumerate(keyset):
        x=104+i*250
        d.dot(x,132,7,col,i)
        d.text(x+16,138,label,18,col,'start',650)
    d.text(1034,138,'Paired 95% intervals by document',17,S,'end')
    ticks=[1,4,8,16,32,64,128]
    def X(k):return 148+137*ticks.index(k)
    def Y(a):return 448-250*a
    d.rect(X(16)-52,165,104,283,PALE,rad=4)
    for k in [0,.25,.5,.75,1]:
        d.line(113,Y(k),1015,Y(k),L1)
        d.text(98,Y(k)+6,int(100*k),17,S,'end')
    d.text(41,318,'Retained or recovered (%)',18,I,'middle',550,'transform="rotate(-90 41 318)"')
    d.line(113,Y(.90),1015,Y(.90),O,1.8,'6 5')
    d.text(120,216,'90% criterion',17,O,'start',600)
    for k in ticks:
        d.text(X(k),476,k,19,I,'middle',700 if k==16 else 500)
    for i,(key,label,col) in enumerate(keyset):
        last=None
        for k in ticks:
            m,lo,hi=metric('store_web',key+str(k))
            x=X(k)-9+18*i
            if last:d.line(last[0],last[1],x,Y(m),col,2.5)
            d.line(x,Y(lo),x,Y(hi),col,2)
            for edge in [lo,hi]:d.line(x-5,Y(edge),x+5,Y(edge),col,1.8)
            d.dot(x,Y(m),6.2,col,i)
            last=x,Y(m)
            if k==16:
                d.text(x-16 if i==0 else x+18,Y(m)+(-17 if not i else 32),f'{100*m:.1f}%',18,col,'end' if not i else 'start',700)
    d.text(558,510,'Directions kept per KV head (ordered categories, out of 128)',18,I,'middle',600)
    d.note('Head-wise linear prediction plus four block means. The same readout basis is used for both curves.')
    d.save()
def davies():
    d=Draw('davies',666,'Reverting the surname weight changes the top prediction','V7 Base  ·  Step 15,259  ·  DCLM shard 267, row 314  ·  One selected case, no population interval',
           'The name appeared before the prediction. The output changes when its attention mass reverts.')
    d.rect(33,116,1014,71,PALE)
    d.text(54,160,'Nick',25,I,'start',550);d.text(115,160,'Davies',25,B,'start',700)
    d.path('M207 150 H490',S,1.7,'4 6',True)
    d.text(355,141,'29 tokens',17,S,'middle',500)
    d.text(515,160,'Mr',25,I,'start',600)
    d.text(562,160,'____',25,T,'start',700)
    d.text(1015,158,'Target token 152',19,S,'end',550)
    d.text(33,230,'Attention on the surname',21,I,'start',700)
    d.text(465,230,'Probability of the next token “Davies”',21,I,'start',700)
    d.line(436,210,436,588,L1,1)
    for i,k in enumerate(['L7','L8']):
        col=[S,B][i];d.dot(258+i*85,263,6,col,i)
        d.text(273+i*85,269,k,17,col,'start',700)
    d.text(35,269,'Head',17,S,'start',600)
    m=d.axis(99,394,282,521,(0,25),[0,5,10,15,20,25],lambda z:str(z),'Attention weight (%)')
    heads=[r for r in data('base-15259_case_heads') if r['answer']=='Davies' and r['cache']=='native']
    for i,item in enumerate(heads):
        y=292+29.8*i
        a,b=[m(100*float(item[k])) for k in ('mass7','mass8')]
        d.text(54,y+6,str(i),17,S,'middle')
        d.line(a,y,b,y,L1,3);d.dot(a,y,6,S);d.dot(b,y,6,B,True)
    x=d.axis(722,962,282,521,(0,25),[0,5,10,15,20,25],lambda z:str(z),'Probability (%)')
    d.text(1038,268,'Rank',17,S,'end',600)
    rr=[r for r in data('base-15259_case') if r['answer']=='Davies' and r['cache']=='native']
    for i,(k,lab) in enumerate([('E','Skip L8'),('B','Reuse L7 reads'),('C','No L8 experts'),('use7mass','Revert name weight'),('add8mass','Update name only'),('A','Full L8')]):
        row=next(r for r in rr if r['intervention']==k);y=295+40.2*i
        u=100*float(row['word_p']);c=T if k=='A' else B if i in (3,4) else S
        d.text(465,y+6,lab,17,I,'start',600)
        d.text(700,y+6,number(u,1),18,c,'end',650)
        d.rect(x(0),y-6,x(u)-x(0),12,c,rad=2)
        d.text(1038,y+6,row['rank'],18,c,'end',600)
    d.note('Only the surname weight is reset in row 4. Other positions keep their relative weights. All ranks use 50,304 tokens.')
    d.save()


def readout():
    d=Draw('readout',714,'What changes when the question changes?','V7 Base  ·  Step 15,259  ·  24 occupation pairs per set  ·  384 matched question pairs per set',
        'Each marker is a signed contribution to the correct occupation margin. The two question states share the same history.')
    d.text(33,137,'Change the donor query only',21,I,'start',700)
    d.label(33,155,207,44,'Person or animal',B,LB)
    d.arrow(240,177,278,177)
    d.label(281,155,235,44,'Read fixed memory',T,LT)
    d.arrow(516,177,554,177)
    d.label(557,155,227,44,'Keep receiver gates',S,PALE)
    d.arrow(784,177,822,177)
    d.label(825,155,222,44,'Score occupation',B,LB)
    d.text(33,240,'Task evidence',18,S,'start',600)
    for x,c,text in [(278,B,'Share of the 11-token fact'),(682,T,'Weights within 8 action tokens')]:
        d.dot(x,234,7,c,c==T);d.text(x+18,241,text,18,c,'start',650)
    m=d.axis(258,1006,269,561,(-.025,.20),[-.02,0,.04,.08,.12,.16,.20],lambda a:number(a,2),'Contribution to the occupation margin (logit)')
    d.line(33,415,1046,415,L1,1)
    for g,(tag,lab) in enumerate([('alloc_action_0','Original roles'),('alloc_reserved_0','Other roles')]):
        d.text(33,350+147*g,lab,18,I,'start',650)
        for j,r in enumerate('789'):
            y=292+49*j+147*g
            d.text(207,y+6,'L'+r,18,S,'middle',600)
            for q,(k,c) in enumerate([('B',B),('W',T)]):
                d.barci(y-8+16*q,m,metric(tag,'m_'+r+k),c,bool(q))
    d.note('All 64 combinations of six weight groups. The two groups shown have paired 95% intervals by occupation pair.')
    d.save()
def carry():
    d=Draw('carry',751,'Does L8 transmit evidence beyond its effect on the next query?','V7 Base  ·  Step 15,259  ·  384 action prompts  ·  Paired 95% bootstrap intervals over 24 occupation pairs',
           'The incremental effect of refreshing both reads is measured relative to reusing L7 reads.')
    d.label(33,121,269,47,'Same question and names',S,PALE,18)
    d.label(33,190,269,47,'Change the career clue',T,LT,18)
    d.path('M302 144 H339 V179 H382',S,2,'',True)
    d.path('M302 213 H339 V179',T,2)
    d.label(385,153,190,52,'Swap state',T,LT)
    d.arrow(575,179,609,179)
    d.label(612,153,161,52,'Run L9',B,LB)
    d.arrow(773,179,816,179)
    d.label(819,153,226,52,'Score both answers',B,LB,18)
    d.text(691,130,'Fixed recipient KV',17,S,'middle',600)
    d.arrow(692,134,692,150,T)
    d.text(33,285,'L8 refresh effect',19,S,'start',600);d.text(1039,285,'Mean',18,S,'end',600)
    f=d.axis(396,926,307,607,(-.02,.46),[0,.1,.2,.3,.4],lambda t:number(t,1),'Occupation margin gain (logit)')
    for j,(lab,k,c) in enumerate([('Total gain over reusing L7 reads','own',B),('Carried by the state','T',T),('Via the L9 readout','Q',S),('With the entire L9 update fixed','all',T),('Norm-matched animal switch','animal',S),('Norm-matched paraphrase','par',S)]):
        m=metric('carry_action_0','m_'+k+'_AB');y=331+50*j
        d.text(32+(20 if j==2 else 0),y+6,lab,18,I,'start',600 if j in [0,1,3] else 400)
        d.barci(y,f,m,c,j>=4)
        d.text(1040,y+6,number(m[0],4),19,c,'end',650)
    d.note('Paired swaps are measured in both directions. Row 3 is included in row 2. Rows 4 to 6 are separate controls.')
    d.save()
def tm():
    d=Draw('tokmix',622,'History enters attention and expert computation separately','V7 Base  ·  L8 only  ·  Replace the history mixture with a norm-matched current state',
           'The comparison changes either a mixer output, an expert input, a top-three router, or a gate.')
    d.label(34,129,218,48,'Past states',T,LT)
    d.label(34,204,218,48,'Current state',S,PALE)
    d.path('M252 153 H301 V190 H366',T,2,'',True)
    d.path('M252 228 H301 V190',S,2)
    d.label(369,166,253,48,'Select the input',B,LB)
    d.path('M622 190 H696 V153 H754',B,2,'',True)
    d.path('M696 190 V228 H754',B,2,'',True)
    d.label(758,129,284,48,'Attention input',B,LB)
    d.label(758,204,284,48,'Expert input',B,LB)
    f=d.axis(361,899,287,477,(-.0005,.005),[0,.001,.002,.003,.004,.005],lambda t:number(t,3),'Excess NLL (nat per target)')
    for j,(k,lab) in enumerate([('a','Attention path'),('f','Expert path'),('input','Only expert computation'),('route','Only top-3 routing'),('gate','Only shared-expert gate')]):
        y=294+j*41
        col=T if j in (1,2) else S
        d.text(33+(24 if j>1 else 0),y+6,lab,18,I,'start',600 if j in (0,1) else 400)
        t=metric('parts_web','tok_'+k)
        d.barci(y,f,t,col)
        d.text(1045,y+6,number(t[0],5),18,col,'end',600)
    d.note('1,024 web documents, 32,768 targets. Paired 95% intervals by document. The last three rows are separate tests.')
    d.save()
def bridge():
    d=Draw('bridge',606,'Where does the remaining token difference matter?','V7 Base  ·  Step 15,259  ·  First 128 history positions  ·  1,024 web documents, 32,768 next-token targets',
           'A query from a particular step reads the within-block residual. Its effect is assessed at one receiving step.')
    d.label(34,126,208,55,'Stored features',B,LB)
    d.arrow(242,153,281,153)
    d.label(283,126,222,55,'Fit F7 by head',B,LB)
    d.arrow(505,153,540,153)
    d.label(542,126,224,55,'Add block means',T,LT)
    d.arrow(766,153,797,153)
    d.label(800,126,247,55,'Restore token details',T,LT)
    d.text(33,229,'Receive every read at L8',20,I,'start',700)
    d.text(570,229,'Restore at each native step',20,I,'start',700)
    d.line(535,209,535,516,L1,1)
    f=d.axis(111,503,260,433,(-.003,.002),[-.003,-.002,-.001,0,.001,.002],lambda t:number(t,3),'NLL gain (nat per target)',16)
    g=d.axis(645,1038,260,433,(-.00025,.00425),[0,.001,.002,.003,.004],lambda t:number(t,3),'NLL gain (nat per target)',16)
    for j,t in enumerate('789'):
        y=283+j*60
        d.text(39,y+6,'Q'+t,19,B,'start',650)
        d.text(572,y+6,'L'+t,19,T,'start',650)
        d.barci(y,f,metric('bridge_web','ce_G'+t),B)
        d.barci(y,g,metric('bridge_web','shap'+t),T,True)
    d.text(34,527,'Same query with and without token details',17,S,'start',500)
    d.text(570,527,'Marginal gains averaged over six orders',17,S,'start',500)
    d.note('Higher is better. Paired 95% intervals by document. The two panels use different interventions and scales.')
    d.save()
def rebuild():
    d=Draw('rebuild',636,'Recovering an aligned value from the existing cache','V7 Base  ·  d = 384  ·  Per-token construction  ·  No future query or target is used',
           'The first route recovers normalized writer inputs from four key directions. The second directly stores those inputs.')
    d.text(33,137,'Saved per token',19,S,'start',600)
    d.text(343,137,'Reconstruct the writers',19,S,'start',600)
    d.text(739,137,'Recombine values',19,S,'start',600)
    for j,t in enumerate((4,7)):
        y=162+98*j
        d.label(33,y,220,59,f'K{t}  ·  4 × 128',B,LB)
        d.arrow(253,y+30,337,y+30)
        d.label(340,y,290,59,f'Infer u{t}  ·  384 channels',B,LB,18)
        d.arrow(630,y+30,727,y+30)
        d.label(731,y,311,59,f'Recompute V{t} and weights',T,LT,18)
    d.label(33,358,220,58,'F4 and V0',T,LT)
    d.path('M253 387 H726',T,2,'',True)
    d.path('M1042 192 H1058 V388 H1043',T,2,'',True)
    d.arrow(886,319,886,354,T)
    d.label(731,357,311,59,'Approximate F7',T,LT)
    d.text(345,379,'Use the earlier mixture of V1 and V2',17,T,'start',650)
    d.line(33,445,1047,445,L1)
    d.text(33,479,'Alternative cache',20,I,'start',650)
    d.label(33,499,190,57,'Store u4 and u7',S,PALE)
    d.arrow(223,527,263,527)
    d.label(266,499,338,57,'Regenerate both keys and values',B,LB,18)
    d.arrow(604,527,646,527)
    d.label(650,499,392,57,'Use the same F4 and V0 correction',T,LT,18)
    d.note('The key inversion needs cross-head constraints. Keeping writer inputs avoids inversion but adds projection work.')
    d.save()


def roles():
    d=Draw('roles',573,'Recognizing an occupation and binding it to a person','V7 Base  ·  Step 15,259  ·  24 occupation pairs per task  ·  384 prompts and 192 counterfactual pairs',
           'Both tasks with two people fail the behavior screen. Each prompt is scored against a matched alternative.')
    for x,c,label in [(34,B,'Correct answer to one prompt'),(509,T,'Correct on both counterfactual prompts')]:
        d.dot(x+6,135,7,c,c==T)
        d.text(x+24,142,label,18,c,'start',650)
    f=d.axis(365,924,168,425,(0,100),[0,25,50,75,100],lambda t:str(t),'Two-choice accuracy (%)')
    for i,(s,lab) in enumerate([('direct_0','One person · explicit role'),('action_0','One person · action clue'),('reserved_0','One person · other roles'),('bind_direct_0','Two people · explicit roles'),('bind_action_0','Two people · action clues')]):
        y=191+i*52
        d.text(33,y+6,lab,19,I,'start',600)
        for j,(k,c) in enumerate([('acc',B),('pair',T)]):
            a=next(q for q in data('base-15259_'+('reserved_qual' if s=='reserved_0' else 'qual')) if q['metric']==k and q['split']==s)
            v=[float(a[x])*100 for x in ['est','lo','hi']]
            d.barci(y-12.5+25*j,f,v,c,j)
            d.text(1040,y-7+25*j,f'{round(v[0]*[384,192][j]/100)}/{[384,192][j]}',17,c,'end',600)
    d.line(33,321,1046,321,L1,1)
    d.note('Whiskers show paired 95% intervals over occupation pairs. The open vocabulary is evaluated separately.')
    d.save()
def overview():
    d=Draw('overview',768,'From a stored surname to a different prediction','V7 Base  ·  One selected web passage  ·  Token 122 is visible in L7, L8 and L9',
           'The label on each branch gives a measured next-token prediction. K7, F7 and V0 stay fixed in the native path.')
    d.text(32,135,'Earlier position',19,S,'start',650)
    d.text(350,135,'Current position',19,S,'start',650)
    d.text(727,135,'Final prediction',19,S,'start',650)
    d.line(316,114,316,580,L1,1)
    d.line(702,114,702,580,L1,1)
    d.label(32,157,248,55,'Nick Davies',B,LB,22)
    d.arrow(156,212,156,247)
    d.label(32,250,248,53,'Initial value V0',T,LT)
    d.arrow(156,303,156,337)
    d.label(32,340,248,57,'L7 adds K7 and F7',B,LB)
    d.arrow(156,397,156,431)
    d.label(32,434,248,57,'K7, V0, F7',T,LT,22)
    d.text(156,527,'One shared cache',17,T,'middle',650)
    d.text(156,552,'No write at L8 or L9',17,S,'middle')
    d.label(353,157,310,55,'Mr ____',S,PALE,22)
    d.arrow(508,212,508,245)
    h=[v for v in data('base-15259_case_heads') if v['cache']=='native' and v['answer']=='Davies']
    for t,y in [(7,247),(8,339)]:
        u=100*statistics.mean(float(v['mass'+str(t)]) for v in h)
        d.label(353,y,310,57,f'L{t}  ·  Name weight {u:.2f}%',B,LB)
    d.arrow(508,304,508,336)
    d.path('M280 463 H334 V275 H348',T,2,'',True)
    d.arrow(334,367,348,367,T)
    d.arrow(508,396,508,425)
    d.label(353,427,310,55,'L8 gates and output',B,LB)
    d.arrow(508,482,508,514)
    d.label(353,516,310,55,'TokMix and L8 experts',B,LB)
    d.arrow(663,543,723,543)
    d.label(727,516,317,55,'L9 and vocabulary head',B,LB)
    d.path('M334 463 V497 H686 V568 H724',T,2,'5 5',True)
    d.arrow(885,516,885,488)
    lines=[('A','Full L8',T),('B','Reuse L7 reads',S),('C','No L8 experts',S),('use7mass','Revert name weight',O)]
    d.text(731,177,'L8 operation',17,S,'start',650)
    d.text(1040,177,'P(Davies)',17,S,'end',650)
    r=[z for z in data('base-15259_case') if z['answer']=='Davies' and z['cache']=='native']
    for i,(k,label,col) in enumerate(lines):
        row=next(z for z in r if z['intervention']==k)
        y=221+i*62
        d.text(731,y,label,18,col,'start',600)
        d.text(1041,y,f"{100*float(row['word_p']):.2f}%",19,col,'end',700)
        d.line(731,y+18,1041,y+18,L1,1)
    d.text(885,482,'Only the full step ranks it first.',18,T,'middle',650)
    d.rect(32,604,1014,78,LT)
    d.text(54,637,'Replace the separate F7 cache with a reconstruction for each past token.',20,T,'start',650)
    recov=next(z for z in data('base-15259_case') if z['answer']=='Davies' and z['cache']=='solve' and z['intervention']=='A')
    d.text(54,663,f"The surname still ranks first. Its probability is {100*float(recov['word_p']):.2f}% with the original L8 computation.",18,I)
    d.note('Head means describe the attention weights. The interventions rerun the remaining computation at the query token.')
    d.save()
def main():
    for fn in [model,unroll,paths,storage,rank,davies,readout,carry,tm,bridge,rebuild,roles,overview]:fn()
    print('figures',len(names))
if __name__=='__main__':main()

