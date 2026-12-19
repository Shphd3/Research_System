"""Generate the two figures and the single-file meeting page from archived scores."""
from pathlib import Path
from html import escape
import csv, json, re
import markdown
home=Path(__file__).resolve().parent
prev=home.parents[2]/'1215'/'four_loop'
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
ops=rows(home/'focus_operations.csv')
exposure=rows(home/'focus_exposure.csv')
q=json.loads((home/'focus_case.json').read_text())
assert len(exposure)==128*12
sample=next(r for r in exposure if r['world']=='82201' and r['store']=='Elm' and r['item']=='ring')
assert [int(sample[k]) for k in ('store_questions','item_questions','pair_questions')]==[65536,32768,256]
assert [q['ops'][f'1_{k}']['word'] for k in ['branch_original','branch_delta','item_delta','joint_delta']]==['pink','white','red','blue']
def selected(key,tag):
    rr=[r for r in ops if (r['field'],r['after'],r['tag'])==(key,'1',tag)]
    assert [int(r['world']) for r in rr]==list(range(82201,82213))
    assert all(int(r['trials'])==(16384 if tag=='random' else 1024) for r in rr)
    return rr
def rate(key,tag,metric='answer'):
    rr=selected(key,tag)
    return 100*sum(int(r[metric]) for r in rr)/sum(int(r['trials']) for r in rr)
assert round(rate('branch','delta','intersection'),2)==86.79
assert sum(int(r['intersection']) for r in selected('branch','delta'))==10665
assert round(rate('branch','random','intersection'),2)==.07
assert [round(rate(k,'delta','fourth_cell'),2) for k in ('branch','item','joint')]==[4.28,.08,95.73]
assert [round(rate(k,'delta'),2) for k in ('branch','item','joint')]==[94.66,95.64,95.73]
ink='#152F45';muted='#425D72'; gray='#6A7E90'; blue='#12578F';amber='#A14915';light='#E9F0F5'
lines=[]
def start(title,desc,h):
    lines.clear()
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {h}" width="900" height="{h}" role="img" aria-label="{title}"><title>{title}</title><desc>{desc}</desc><rect width="900" height="{h}" fill="white"/><g font-family="Noto Sans CJK SC,PingFang SC,Microsoft YaHei,sans-serif">')
def label(x,y,s,size=16,c=ink,b=400,a='start'):
    lines.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{b}" text-anchor="{a}">{escape(str(s))}</text>')
def rect(x,y,w,h,c,r=1):
    if w>0 and h>0:lines.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}" rx="{r}"/>')
def end(name):
    lines.append('</g></svg>')
    (home/name).write_text('\n'.join(lines))
start('查表时，换一个条件，答案移到哪一格？','左边是世界 82201 留出表 22。右边是 E13 Rec 首轮末干预后各自目标的最终命中率。每一列短柱为同一个世界。',223)
label(6,22,'一道原题',18,ink,700)
label(100,22,'查甲店的戒指',17,blue,700)
for i,txt in enumerate(['戒指','灯']):label(117+104*i,53,txt,16,muted,500,'middle')
for j,txt in enumerate(['甲店','乙店']):label(10,90+51*j,txt,17,ink,500)
for i,(name,sub) in enumerate([('pink','原答案'),('red','只换商品'),('white','只换店'),('blue','两项都换')]):
    x=67+(i%2)*104; y=61+(i//2)*51
    col=[ink,blue,blue,amber][i]
    rect(x,y,100,48,['#E8EEF3','#E9F4FB','#E9F4FB','#FFF0E2'][i],3)
    label(x+50,y+19,name,18,col,700,'middle');label(x+50,y+40,sub,14.5,col,500,'middle')
label(7,187,'保持问题和表格里的文字不变。',15,muted)
rect(284,7,1,181,'#CFDCE4')
label(301,22,'12,288 道低频题',17,ink,700)
label(449,22,'答出目标码的比例（%）',16,ink,700)
label(816,22,'12 个世界',16,ink,700,'middle')
for percent in [0,25,50,75,100]:
    x=427+2*percent;rect(x,39,1,117,'#DAE3EB');label(x,177,percent,14,muted,400,'middle')
for j,(field,name) in enumerate([('branch','只换店'),('item','只换商品'),('joint','两项都换')]):
    y=57+41*j
    label(301,y+5,name,16.8,ink,600)
    for idx,(tag,c) in enumerate([('delta',blue),('random',gray)]):
        val=rate(field,tag)
        rect(427,y-12+idx*14,2*val,10,c)
        label(712,y-1+idx*17,f'{val:.2f}%',16 if not idx else 14.5,blue if not idx else muted,700 if not idx else 400,'end')
        for k,r in enumerate(selected(field,tag)):
            x=736+13*k+idx*5.5;v=int(r['answer'])/int(r['trials'])
            rect(x,y-13,5,26,light);rect(x,y+13-v*26,5,v*26,c)
for k in (0,3,7,11):label(741+13*k,177,k+1,14.5,muted,400,'middle')
label(7,213,'每个世界 1,024 问。每问做 16 次随机对照。',14.5,muted)
label(889,213,'蓝色为定向改动，灰色为等幅随机改动。短柱高度为 0–100%。',14.5,muted,400,'end')
end('08-conditional.svg')
all_rows=rows(prev/'readout.csv')
cuts=rows(prev/'thresholds.csv')
def first(panel,loop,block):
    same=lambda t: (int(t['panel']),int(t['loop']),t['block'])==(panel,loop,block)
    hits=[int(t['k']) for t in all_rows if same(t) and float(t['all'])<=.01]
    a,=[t for t in cuts if same(t) and t['grid']=='native' and t['group']=='all' and float(t['tol'])==.01]
    assert min(hits)==int(a['first'])
    return min(hits), a['previous']==''
assert all(first(0,t,b)==first(1,t,b) for t in [1,4] for b in 'QKVO')
assert [first(0,t,b)[0] for b in 'QV' for t in (1,4)]==[448,16,704,576]
start('同一层运行四轮，各项计算最少保留多少个方向能过线？','DCLM 下一个词元预测。数值是当前档位中，平均损失增量不超过 0.010 nat 每词元的最小过线档。第 1、4 轮另用第二批文本核对。',220)
label(6,22,'保留方向数',17,ink,700)
for n in range(4):
    x=186+178*n
    label(x+76,22,'Loop '+str(n+1),17,ink,700,'middle')
    for j,(b,desc) in enumerate(zip('QKVO',['提出查询','标记匹配信息','传递内容','写回结果'])):
        y=48+j*32
        col=[blue,gray,amber,gray][j]
        if n==0:
            label(9,y+6,b,18,col,700);label(40,y+6,desc,16,ink,500)
        val,edge=first(0,n+1,b)
        rect(x,y-8,90,14,light);rect(x,y-8,90*val/1024,14,col)
        label(x+151,y+5,('≤' if edge else '')+str(val),17,col if j in (0,2) else muted,700 if j in (0,2) else 500,'end')
label(6,181,'每格单独测试。满格为 1,024 个方向。≤ 表示最小测试档已达标，更小的非零档未测。',15,muted)
label(6,208,'DCLM 两批文本，每批 64 条序列，各抽 2,048 个位置。首末轮两批结果一致，中间两轮只测第一批。',15,muted)
end('09-loop-width.svg')

# Reuse the existing offline worked example, without external dependencies.
doc=(home/'speaker.md').read_text()
front,back=doc.split('\n---\n',1)
speech,notes=back.split('## 组会上可能被问到的问题')
notes=notes.split('[一页讲义]')[0]
frame=(home/'focus.html').read_text()
prefix=frame.split('<h1>')[0]
prefix=prefix.replace('公共判断如何用于少见组合','公共能力怎样用于低频组合，循环计算有哪些变化').replace('四轮合成查表任务　·　E13 补充分析','受控查表　·　自然文本预测').replace('切换例题','试一试换店').replace('定义与答疑','会前备答')
example='<section id="case"'+frame.split('<section id="case"')[1].split('</section>')[0]+'</section>'
script='<script>'+frame.split('<script>')[-1]
body=markdown.markdown(front)
body=re.sub(r'<p><img [^>]*?src="(.*?)"[^>]*?/></p>',lambda m:'<figure>'+(home/m[1]).with_suffix('.svg').read_text()+'</figure>',body)
body=body.replace('<p><strong>1．','<p class="claim"><strong>1．').replace('<p><strong>2．','<p class="claim"><strong>2．')
body=body.replace('</figure>\n<p>','</figure>\n<p class="read">').replace('<p><strong>H','<p class="hyp"><strong>H')
body=body.replace('<p>如果','<p class="reject">如果').replace('<p><strong>下一步','<p class="end"><strong>下一步')
body=body.replace('<h2>结论</h2>','<h2>结论</h2><span class="aside">图一先看左边的原题，再看右边所有低频题的结果。窄屏可左右滑动图表。</span>')
body=body.replace('<p class="claim"><strong>2．',example+'<p class="claim"><strong>2．')
assert body.count('<svg ')==2
page=prefix+body+'<aside><details id="speech"><summary>一分钟口述</summary>'+markdown.markdown(speech.strip().split('## 一分钟口述')[-1])+'</details><details id="answer"><summary>组会备答与证据来源</summary>'+markdown.markdown(notes)+'</details></aside>'+script
(home/'speaker.html').write_text(page)
