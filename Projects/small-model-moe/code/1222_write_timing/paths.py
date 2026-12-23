import os
from pathlib import Path
dest=Path(os.environ['TW_FIG'])
navy='#183048';blue='#1b629c';teal='#007668';red='#ad4a20';gray='#52667a'
def begin(w,h,title,key):
    global s,id
    id=key
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><title>{title}</title><rect width="100%" height="100%" fill="white"/><defs><marker id="{id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#708499"/></marker></defs>']
def tx(x,y,t,c=navy,size=20,weight=500,anchor="middle"):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}">{t}</text>')
def rect(x,y,w,h,fill,r=8):
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
def arr(x,y,X,Y):
    s.append(f'<path d="M{x} {y} L{X} {Y}" stroke="#708499" stroke-width="2.2" marker-end="url(#{id})"/>')
def save(name): (dest/(name+'.svg')).write_text(''.join(s)+'</svg>')
if __name__=='__main__':
    begin(990,475,'Which state is written, and when does it become readable?','p18')
    tx(20,35,'One final write, four ways to use it',size=27,weight=700,anchor="start")
    tx(20,66,'All ten layers run. Only the memory path changes. The same L7 writer is used throughout.',gray,19,400,'start')
    for x,tt in [(207,'Source state'),(421,'Input processing'),(630,'L6 reads'),(856,'L7–L9 read')]:tx(x,112,tt,gray,19,700)
    for i,(letter,source,prep,start,mem) in enumerate([('A','After L6','L7','Old KV','KV from A'),('B','Before L6','L6','Old KV','KV from B'),('C','Before L6','L6','KV from B','KV from B'),('D','Before L6','L7*','Old KV','KV from D')]):
        y=154+74*i
        tx(42,y+9,letter,navy,25,700)
        for x,w,label in [(207,170,source),(421,153,prep),(630,162,start),(856,192,mem)]:
            col,fill=({'Old KV':(gray,'#eef2f6'),'KV from A':(blue,'#e4effb'),'KV from B':(red,'#fbecdf'),'KV from D':(teal,'#dff3ee'),'After L6':(blue,'#e4effb'),'Before L6':(red,'#fbecdf'),'L7':(blue,'#e4effb'),'L6':(red,'#fbecdf'),'L7*':(teal,'#dff3ee')})[label]
            rect(x-w/2,y-26,w,52,fill);tx(x,y+7,label,col,21,700)
        arr(298,y,337,y)
        if i==2:arr(506,y,542,y);arr(719,y,752,y)
        else:s.append(f'<path d="M505 {y} L523 {y} V{y+35} H736 V{y} H754" fill="none" stroke="#708499" stroke-width="2.2" marker-end="url(#p18)"/>')
    tx(20,454,'* D uses L7 mixing and normalization with the L5 output in place of the L6 output.',gray,19,400,'start')
    save('paths')
