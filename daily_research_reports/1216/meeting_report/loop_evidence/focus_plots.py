"""Plot within-world rates from focus_counts.csv, preserving failed worlds."""
import csv,html
from pathlib import Path
root=Path(__file__).resolve().parent
obs=list(csv.DictReader((root/'focus_counts.csv').open()))
ink='#132F45';gray='#6D8495';muted='#425E73';blue='#145890';orange='#AC4F19';teal='#256669'
def text(x,y,value,pt=16,col=ink,weight=400,anchor='start'):
    add(f'<text x="{x}" y="{y}" fill="{col}" font-weight="{weight}" text-anchor="{anchor}" font-size="{pt}">{html.escape(str(value))}</text>')
def rect(x,y,w,h,col):
    if w>0 and h>0:add(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="1" fill="{col}"/>')
def board(name,title,note,cols):
    global add
    lines=[];add=lines.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="244" viewBox="0 0 900 244" role="img" aria-label="{title}"><title>{title}</title><desc>{note}</desc><rect width="900" height="244" fill="white"/><g font-family="Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif">')
    text(9,24,'操作与计分',17,ink,700);text(242,24,title,17,ink,700);text(651,24,'逐个世界的结果（%）',17,ink,700)
    for n in range(0,101,25):
        x=245+2.83*n
        rect(x,40,1,145,'#D8E4EB');text(x,204,n,15,muted,400,'middle')
    for i,(lbl,step,arm,column,color) in enumerate(cols):
        rows=[t for t in obs if t['tag']==arm and int(t['after'])==step]
        assert [int(t['world']) for t in rows]==list(range(82201,82213))
        v=[100*int(c[column])/int(c['trials']) for c in rows]
        y=57+37*i
        mean=sum(v)/len(v)
        text(9,y+6,lbl,17,color if color in (blue,orange) else ink,700 if color==blue else 400)
        rect(245,y-10,2.83*mean,20,color)
        text(614,y+6,f'{mean:.2f}%',18,ink if color==gray else color,700,'end')
        for ix,val in enumerate(v):
            rect(650+20*ix,y-13,15,26,'#E6EEF3')
            rect(650+20*ix,y+13-.26*val,15,.26*val,color)
    for j in range(12):text(658+20*j,204,j+1,14,muted,400,'middle')
    text(8,234,note,15,muted)
    text(887,234,'各列同一世界，柱高 0–100%',15,muted,400,'end')
    add('</g></svg>')
    (root/(name+'.svg')).write_text('\n'.join(lines))
board('04-transfer','答出新分部口令的比例（%）','每个世界 1,024 问。不同轮次的分部变化都从该轮的常规题单独估计。',[
('首轮后 · 等幅随机改动',1,'random','word',gray),
('首轮后 · 移入分部变化',1,'delta','word',blue),
('第三轮后 · 移入分部变化',3,'delta','word',orange),
('第三轮后 · 换完整末词状态',3,'direct','word',teal)])
board('05-joint','命中新分部同一物品的比例（%）','第一轮末干预。前两行有重叠，第三行只计同一题中两项都命中。',[
('定向改动 · 第二轮选中',1,'delta','loc',teal),
('定向改动 · 最终答出',1,'delta','word',teal),
('定向改动 · 两项都中',1,'delta','joint',blue),
('随机改动 · 两项都中',1,'random','joint',gray)])

# The new main figures compare each intervention with the matched random direction.
ops=list(csv.DictReader((root/'focus_operations.csv').open()))
def paired_plot(name,goal,labels,caption):
    global add
    lines=[];add=lines.append
    s=len(labels); height=101+s*43
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}" role="img" aria-label="{goal}"><title>{goal}</title><desc>{caption} E13 Rec。定向与同幅度随机干预，按 12 个世界等权平均。</desc><rect width="900" height="{height}" fill="white"/><g font-family="Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif">')
    text(8,23,goal,17,ink,700)
    text(397,23,'命中率（%）',16,ink,700,'end')
    text(530,23,'定向',16,blue,700,'end');text(615,23,'随机',16,gray,700,'end')
    text(762,23,'12 个世界各自的命中率',16,ink,700,'middle')
    for n in range(0,101,25):
        x=203+2.41*n
        rect(x,36,1,43*s,'#CFDCE4');text(x,55+43*s,n,15,muted,400,'middle')
    for j,(label,t,feature,col) in enumerate(labels):
        y=56+j*43
        text(8,y+5,label,16.6,ink,700 if j==2 else 400)
        for op,c,k in [('delta',blue,0),('random',gray,1)]:
            rows=[v for v in ops if (v['tag'],int(v['after']),v['field'])==(op,t,feature)]
            assert [int(v['world']) for v in rows]==list(range(82201,82213))
            vals=[100*int(v[col])/int(v['trials']) for v in rows]
            avg=sum(vals)/12
            text(530 if k==0 else 615,y+6,f'{avg:.2f}%',18,c if k==0 else muted,700 if k==0 else 400,'end')
            rect(203,y-12+14*k,avg*2.41,10,c)
            for i,a in enumerate(vals):
                x=645+21*i+7*k
                rect(x,y-13,6.8,26,'#EAF0F4');rect(x,y+13-.26*a,6.8,.26*a,c)
    for i in range(12):text(652+21*i,55+43*s,i+1,14,muted,400,'middle')
    text(8,height-14,caption,14.8,muted)
    text(890,height-14,'左为定向，右为随机。柱高 0–100%',14.5,muted,400,'end')
    add('</g></svg>')
    (root/(name+'.svg')).write_text('\n'.join(lines))
paired_plot('06-combination','新的取货码答对了吗？',[
    ('只换店，商品不变',1,'branch','answer'),('只换商品，店不变',1,'item','answer'),
    ('店和商品一起换',1,'joint','answer')],'E13 首轮末干预。每个世界 1,024 问，每问有 16 次等幅随机对照。')
paired_plot('07-rounds','何时改店名判断？',[
    ('首轮后 · 次轮排第一',1,'branch','next_top'),('首轮后 · 最终答出',1,'branch','answer'),
    ('首轮后 · 同题两项都中',1,'branch','intersection'),('第三轮后 · 最终答出',3,'branch','answer')],
    'E13 只换店。目标是新店的同一商品。每个世界 1,024 问。')
