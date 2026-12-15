"""Rebuild the figures from measured E03 data. Paths: execution root, figure directory."""
import html,sys,json,csv
from pathlib import Path
import numpy as np

root,dest=map(Path,sys.argv[1:3]);dest.mkdir(parents=True,exist_ok=True)
results=root/'results'
rows={(x['layer'],x['read'],x['metric']):x for x in csv.DictReader(open(results/'results.csv')) if x['style']=='name'}
def val(l,b,k,f='mean'): return float(rows[str(l),b,k][f])
ink='#172f45'; muted='#51677b'; sea='#00786e'; blue='#4160aa'; red='#b8452f'; gray='#64798b'; grid='#d7e1e6'
W=1060
def begin(h,title,sub):
    global el
    el=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img"><title>{html.escape(title)}</title><desc>{html.escape(sub)}</desc><style>text{{font-family:"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}}</style>']
    rect(0,0,W,h,'#ffffff')
    txt(28,43,title,31,ink,700)
    txt(29,79,sub,19,muted)
def txt(x,y,label,sz=18,c=ink,w=400,anchor='start'):
    el.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-size="{sz}" font-weight="{w}">{html.escape(str(label))}</text>')
def mid(x,y,label,sz=18,c=ink,w=400):txt(x,y,label,sz,c,w,'middle')
def line(x,y,u,v,c=grid,w=1.5,dash=''):
    el.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
def rect(x,y,w,h,c,r=0,stroke='none',lw=1.5):
    el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{stroke}" stroke-width="{lw}"/>')
def dot(x,y,r,c,stroke='none',w=1.5):
    el.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{stroke}" stroke-width="{w}"/>')
def put(name):
    (dest/(name+'.svg')).write_text('\n'.join(el)+'</svg>\n')
def object_icon(x,y,calc):
    el.append(f'<g transform="translate({x} {y})">')
    if calc:
        rect(-25,-34,50,67,ink,6)
        rect(-18,-26,36,15,'#e0f3e5',2)
        for rr in range(3):
            for cc in range(3):
                rect(-18+13*cc,-5+12*rr,10,9,'#fbb76a' if cc==2 else '#f7f9fc',1.7)
    else:
        line(0,0,0,29,ink,5);rect(-19,26,38,6,ink,3)
        line(15,-8,15,12,ink,2);dot(15,14,3,ink)
        el.append(f'<path d="M-15 -31 H15 L29 2 H-29Z" fill="#fff9df" stroke="{ink}" stroke-width="4" stroke-linejoin="round"/>')
        dot(0,5,4,ink)
    el.append('</g>')
def locker():
    case=json.loads((results/'examples.json').read_text())['lost']
    assert (case['family'],case['query'],case['flip'])==(3,0,0)
    for part in json.load(open(root/'full/receipt.json'))['shards']:
        with np.load(root/'full'/part['name']) as z:
            ix=np.flatnonzero(np.all(z['keys']==[3,0,0,0],axis=1))
            if len(ix):
                y=z['native'][ix[0]]
                edit=z['scores'][ix[0],:,1,0]
                break
    assert case['colors']==['orange','silver','gold','purple']
    probs=[np.exp(x[:4]-x[0]-x[4])*100 for x in [y,*edit]]
    (results/'locker.json').write_text(json.dumps([x.tolist() for x in probs]))
    xs=[211,436,661,886]
    for idx,l in enumerate([3,13,23]):
        begin(636,'Laura 的计算器放在哪个柜子？',f'同一道实测题   /   只在 L{l} 按句平均 V。下方比较四个颜色词在全词表中的预测概率。')
        for j,name in enumerate(['Laura','Maria']):
            a=xs[2*j]-85;b=xs[2*j+1]+85
            line(a,116,b,116,'#b2c1cb',2)
            rect((a+b)/2-56,94,112,34,'white')
            mid((a+b)/2,123,name,21,ink,700)
        for j,x in enumerate(xs):
            c=['#cb6820','#697f91','#b1811e','#7761a1'][j]
            tint=['#fce4cb','#e2e9ee','#fbedb4','#ede4f8'][j]
            rect(x-84,143,168,128,tint,9,c,3)
            rect(x-73,155,146,104,'#ffffff',5,c,1.5)
            rect(x-74,245,148,13,c,2)
            for a in range(3):line(x-63,166+5*a,x-46,166+5*a,c,2)
            rect(x+56,191,6,22,c,3)
            object_icon(x,211,j%2==0)
            mid(x,302,['橙柜 · 计算器','银柜 · 台灯','金柜 · 计算器','紫柜 · 台灯'][j],21,ink,700)
        rect(280,329,27,15,gray,2);txt(317,343,'原始模型',19)
        rect(526,329,27,15,sea,2);txt(564,343,f'L{l} 按句平均后',19)
        for v in (0,10,20,30):
            yy=554-6.0*v
            line(98,yy,1010,yy)
            txt(84,yy+6,f'{v}%',17,muted,400,'end')
        for j,x in enumerate(xs):
            for dx,vs,c in [(-37,probs[0],gray),(37,probs[idx+1],sea)]:
                v=vs[j];yy=554-v*6.
                rect(x+dx-24,yy,48,v*6,c,3)
                mid(x+dx,yy-8,f'{v:.1f}%',19,c,700)
        line(98,554,1010,554,'#98a9b4',1.7)
        note='橙柜仍领先金柜，银柜却升至第一。只比两台计算器的柜色，会漏掉这次错误。' if l==23 else '正确答案是橙柜。平均后橙柜仍排第一。切换到 L23 可查看同一题的另一种结果。'
        txt(30,606,note,19,ink,600)
        put('locker'+str(l))
def flow():
    source=json.load(open(results/'verification.json'))['transitions']
    for l in [3,13,23]:
        ((staybad,gained),(lost,kept))=source[f'name/{l}/S']
        begin(560,f'L{l} 按句平均后，哪些题保住了答案？','1,024 对题。每对题都要在调换柜色前后答对，才算通过。带子的宽度对应题对数。')
        x0=239;x1=820;y0=143;scale=.305;gap=30
        mid(x0,120,'原始逐词 V',20,ink,700);mid(x1,120,'按句平均 V',20,ink,700)
        left2=y0+(lost+kept)*scale+gap
        right2=y0+(gained+kept)*scale+gap
        def band(y,z,n,color):
            h=n*scale
            el.append(f'<path d="M{x0} {y} C490 {y},570 {z},{x1} {z} v{h} C570 {z+h},490 {y+h},{x0} {y+h} Z" fill="{color}"/>')
        band(y0,y0,kept,'#9ad7c9')
        band(left2+gained*scale,right2+lost*scale,staybad,'#dce4eb')
        band(left2,y0+kept*scale,gained,blue)
        band(y0+kept*scale,right2,lost,red)
        for x,y,n,col in [(x0,y0,lost+kept,sea),(x0,left2,gained+staybad,gray),(x1,y0,kept+gained,sea),(x1,right2,lost+staybad,gray)]:
            rect(x-6,y,12,n*scale,col,1)
        for x,sy,num1,num2 in [(119,left2,kept+lost,gained+staybad),(939,right2,kept+gained,lost+staybad)]:
            for yy,label,n in [(y0,'两版都答对',num1),(sy,'至少错一版',num2)]:
                mid(x,yy+n*scale*.5-8,label,18,muted)
                mid(x,yy+n*scale*.5+27,str(n)+' 对',29,ink,700)
        mid(530,218,f'继续答对  {kept} 对',24,'#104d4a',700)
        mid(530,449,f'仍未通过  {staybad} 对',21,ink,600)
        for x,yy,caption,c,anchor in [(355,296 if l==23 else 310,f'丢失 {lost} 对',red,'middle'),(701,300 if l==23 else 312,f'新增 {gained} 对',blue,'middle')]:
            rect(x-72,yy-23,144,32,'#fff',7);txt(x,yy,caption,19,c,700,anchor)
        line(32,511,1028,511)
        txt(36,542,f'只看原来答对的 {kept+lost} 对，丢失 {lost} 对（{100*lost/(kept+lost):.2f}%）。另有 {gained} 对由错转对。',20,ink,600)
        put('flow'+str(l))
def aligned():
    begin(926,'句内相似性、预测损失和丢失的答案','直接问物品名  /  128 个故事。点是均值，细线为按故事重抽的逐项 95% 区间。')
    for x,c,label in [(271,ink,'原始 V'),(500,sea,'按句平均'),(756,blue,'错位平均')]:
        if c==blue:rect(x-8,109,16,16,c,1)
        else:dot(x,117,8,c)
        txt(x+19,124,label,20,c,600)
    for n,(title,k,branches,lo,hi,ticks) in enumerate([
        ('同句减跨句的余弦相似度差','similarity',['P'],-.04,0,[-.04,-.03,-.02,-.01,0]),
        ('交叉熵增量（nat） · 负数表示平均预测改善','dCE',['S','X'],-.12,0,[-.12,-.09,-.06,-.03,0]),
        ('原来答对的 628 对题中，至少一版答错的比例','loss',['S','X'],0,.21,[0,.05,.10,.15,.20])]):
        top=194+n*235
        txt(32,top-22,title,21,ink,700)
        yy=lambda v:top+147*(hi-v)/(hi-lo)
        for v in ticks:
            y=yy(v)
            line(129,y,1020,y,grid if v else '#8097a6',1.3)
            lab=f'{v:.0%}' if n==2 else (f'{v:.2f}' if v else '0')
            txt(109,y+6,lab.replace('-','−'),17,muted,400,'end')
        for li,(l,x) in enumerate(zip([3,13,23],[262,570,878])):
            mid(x,top+176,'L'+str(l),20,ink,700)
            for b in branches:
                c={'P':ink,'S':sea,'X':blue}[b]; xx=x+{'P':0,'S':-60,'X':60}[b]
                v=val(l,b,k); a=yy(val(l,b,k,'hi')); z=yy(val(l,b,k,'lo'))
                line(xx,a,xx,z,c,2.6);line(xx-8,a,xx+8,a,c,2);line(xx-8,z,xx+8,z,c,2)
                if b=='X':rect(xx-6,yy(v)-6,12,12,c,1)
                else:dot(xx,yy(v),6,c)
                label=(f'{v:.2%}' if n==2 else f'{v:.4f}').replace('-','−')
                mid(xx,a-10 if a>top+26 else z+24,label,18,c,700)
    line(27,859,1033,859)
    txt(29,887,'上图比较相同词距的词对。下两图在同一批题上做干预。每次只改一层，其他条件相同。',18,muted)
    txt(29,913,'错位组分别移 4 位和 5 位，先独立计分再平均。三处层点无法建立普遍的预测规律。',18,muted)
    put('aligned')
def position():
    begin(565,'同一层的正反作用会互相抵消','L23   /   按所问记录在故事中的位置拆开。横轴是扣除无关换柜后的分差变化 F（logit）。')
    xx=lambda v:640+v*485
    for v in [-.6,-.4,-.2,0,.2,.4,.6]:
        x=xx(v)
        line(x,161,x,453,'#8195a1' if v==0 else grid,2 if v==0 else 1.25)
        mid(x,480,('%+.1f'%v if v else '0').replace('-','−'),17,muted)
    for x,c,label in [(54,gray,'逐词'),(184,sea,'按句平均')]:
        if c==sea:rect(x-7,118,14,14,c,1)
        else:dot(x,125,7,c)
        txt(x+16,132,label,19,c,600)
    mid(470,132,'←  更偏向原来的颜色',19,red,600)
    mid(820,132,'更偏向换入的颜色  →',19,sea,600)
    for j,s in enumerate(['第一人 · 物品甲','第一人 · 物品乙','第二人 · 物品甲','第二人 · 物品乙']):
        y=195+j*72
        mid(67,y+7,f'第 {j+1} 句',19,ink,600)
        txt(137,y+7,s,18,muted)
        for b,y1,c in [('P',y-15,gray),('S',y+15,sea)]:
            k=f'F_q{j}';v=val(23,b,k)
            x=xx(v);lo=xx(val(23,b,k,'lo'));hi=xx(val(23,b,k,'hi'))
            line(lo,y1,hi,y1,c,3.6)
            line(lo,y1-6,lo,y1+6,c,1.7);line(hi,y1-6,hi,y1+6,c,1.7)
            if b=='P':dot(x,y1,6,c)
            else:rect(x-6,y1-6,12,12,c,1)
            txt(hi+10 if v<.4 else lo-10,y1+6,f'{v:+.3f}'.replace('-','−'),17,c,700,'start' if v<.4 else 'end')
    line(32,501,1028,501)
    txt(30,527,'每个位置 512 条，来自同一批 128 个故事。线段为逐项 95% 区间。',18,muted)
    txt(30,553,'人名顺序和句子位置一起变化。这张图只能定位差异，还不能解释差异的来源。',18,muted)
    put('positions')
locker()
flow()
aligned()
position()
begin(497,'四句话不变，只改变哪些词位共用一份 V','分组示意   /   每个圆点代表一个词位。虚线标出原来的句界。颜色表示位置来源，不表示数值。')
cols=['#bd591b','#647b91','#aa7c0b','#73519e']
start=185;step=23
for i,n in enumerate(['橙柜 · 计算器','银柜 · 台灯','金柜 · 计算器','紫柜 · 台灯']):
    x=start+(9*i+4)*step
    mid(x,126,n,20,cols[i],700)
    if i>0:line(x-4.5*step,103,x-4.5*step,420,'#8297a8',1.7,'5 6')
for k,(name,y) in enumerate([('逐词',166),('按句平均',266),('错位 4 格',372)]):
    txt(30,y+7,name,21,ink,700)
    if k:
        for j in range(4):
            offset=0 if k==1 else 4
            ids=[(j*9+offset+i)%36 for i in range(9)]
            ranges=[ids] if 35 not in ids[:-1] else [ids[:ids.index(35)+1],ids[ids.index(35)+1:]]
            for group in ranges:
                left=start+group[0]*step-9;w=step*(len(group)-1)+18
                rect(left,y-21,w,42,'#edf7f5',10,sea,2.3)
                mid(left+w/2,y+54,('均值 '+str(j+1) if k==1 else '组 '+'ABCD'[j]),17,sea,600)
    for j in range(36):
        x=start+j*step
        dot(x,y,6.7,cols[j//9])
        if k==0 and j%9==6:dot(x,y,10,'none',ink,1.4)
    if k==0:
        for i,tok in enumerate(['6','15','24','33']):
            mid(start+(i*9+6)*step,y+32,tok,16,muted)
line(29,438,1025,438)
txt(31,472,'错位后，D 组跨过首尾。另做一次只写中间两句的检查，排除这处拼接直接写入的影响。',19,muted)
put('groups')
