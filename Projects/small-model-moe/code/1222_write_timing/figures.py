from paths import *
import paths as g
import csv
L=Path(os.environ['TW_LOG'])
def line(x,y,X,Y,col,w=2,dash=''):
    g.s.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
def dot(x,y,col,r=6):
    g.s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>')
def chart():
    rows={x['metric']:x for x in csv.DictReader(open(L/'effects.csv')) if x['step']=='15259' and x['panel']=='main'}
    begin(960,488,'Excess next-token loss relative to A (95% paired intervals)','q18')
    tx(22,37,'What does the original L7 write protect?',navy,27,700,'start')
    tx(22,68,'V7 Base  ·  Step 15,259  ·  1,024 documents  ·  32,768 targets',gray,19,500,'start')
    def loc(v):return 289+3880*v
    for t in range(6):
        x=loc(t*.02);line(x,117,x,421,'#d4dfea',1.4)
        tx(x,448,f'{t*.02:.2f}',gray,18)
    tx(825,104,'Mean [95% CI]',gray,18,700)
    tx(489,104,'Lower is better',gray,18)
    line(loc(.001),117,loc(.001),420,'#985200',2,'4 4')
    for i,(key,name,col) in enumerate([('B-A','B  Earlier state',red),('C-A','C  Earlier use',red),('D-A','D  L7 processing',teal),('D6-A','D6  Earlier use of D',teal),('Past-A','D  Past tokens only',blue),('Self-A','D  Current token only',blue)]):
        y=138+52*i;row=rows[key];v,lo,hi=[float(row[k]) for k in ('mean','lo','hi')]
        tx(22,y+7,name,col,20,700,'start')
        line(loc(0),y,loc(v),y,col+'36',12)
        line(loc(lo),y,loc(hi),y,col,3);dot(loc(v),y,col)
        for x in (lo,hi):line(loc(x),y-7,loc(x),y+7,col)
        tx(828,y+7,f'{v:.4f}  [{lo:.4f}, {hi:.4f}]',navy,18,500)
        if i in (1,3):line(20,y+26,941,y+26,'#bdcddc',1)
    tx(480,478,'Excess loss (nat/token)     ·     Dashed line at 0.001',gray,18,500)
    save('effects')
def causal():
    begin(970,435,'How do earlier states reach later readers?','h18')
    tx(20,36,'Which path carries the L6 update?',size=27,weight=700,anchor='start')
    tx(20,70,'At each query position, keep the actual L6 output on the residual path.',gray,20,500,'start')
    for x,y,w,labels,c,bg in [(16,129,180,['L5 output','Before L6'],red,'#fbecdf'),(267,129,200,['L6 output','After L6'],blue,'#e4effb'),(565,129,135,['Query','L7'],blue,'#e4effb'),(775,129,170,['Read','L7–L9'],navy,'#e8edf3'),(297,291,252,['L7 input processing','Mix and normalize'],teal,'#dff3ee'),(652,291,230,['L7 writer','Key and fused value'],teal,'#dff3ee')]:
        rect(x,y,w,82,bg)
        tx(x+w/2,y+32,labels[0],c,21,700);tx(x+w/2,y+60,labels[1],c,18)
    arr(201,170,260,170);arr(473,170,558,170);arr(706,170,768,170)
    arr(558,332,644,332)
    g.s.append(f'<path d="M106 211 V332 H290" fill="none" stroke="{red}" stroke-width="3" marker-end="url(#h18)"/>')
    tx(176,311,'D only',red,20,700)
    g.s.append(f'<path d="M367 211 V284" fill="none" stroke="{blue}" stroke-width="3" marker-end="url(#h18)"/>')
    tx(420,260,'A only',blue,20,700)
    arr(861,285,861,218)
    tx(20,412,'D substitutes the L5 output in both inputs to the writer. All reader layers still run.',gray,19,500,'start')
    save('branch')
if __name__=='__main__':
    causal()
    if (L/'effects.csv').exists():chart()
