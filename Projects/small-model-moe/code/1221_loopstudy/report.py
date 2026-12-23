"""Build a single-file reading interface. Scientific plots and data have no network dependencies."""
import csv,json,sys,re
from pathlib import Path
from html import escape
from functools import lru_cache
o,l,d=map(Path,sys.argv[1:4])
@lru_cache(None)
def table(name):
    with open(l/(name+'.csv'),encoding='utf8') as f:return list(csv.DictReader(f))
def get(name,**fields):
    result=[r for r in table(name) if all(r[k]==v for k,v in fields.items())]
    assert len(result)==1,(name,fields,len(result))
    return result[0]
def ints(row):return [float(row[k]) for k in ('est','lo','hi')]
def fig(name):
    code=(d/(name+'.svg')).read_text()
    return '<div class="slide" tabindex="0">'+code+'</div>'
models={'base-15259':'V7 Base · 15,259','nomix-15259':'V7 NoMix · 15,259','unet2-15259':'V7 Unet2 · 15,259','full-15259':'V6 Mix · 15,259','base-6000':'V7 Base · 6,000'}
modes={'A':'完整重读','B':'全部沿用旧读','source':'只重读晚期路 · 8 头','F':'只重读晚期路 · 6 头','sameV':'只重读直读路 · 同六头','W8':'换成另一问题的 Q8','E':'跳过 L8 更新','D':'拿掉 L8 的专家输出'}
s8={};s10={}
for case in models:
    s8[case]={};s10[case]={}
    for path in modes:
        s8[case][path]={}
        for part in ['jobs','things','all']:
            rs=[r for r in table('specificity') if r['case']==case and r['part']==part and r['vs']=='within' and r['path']==path]
            values={r['measure']:ints(r) for r in rs}
            assert {'T','U','I','acc','nll','both'}<=values.keys()
            assert abs(values['T'][0]-values['U'][0]-values['I'][0])<2e-7
            s8[case][path][part]=values
    for part in ['jobs','things','jobs_minus_things']:
        s10[case][part]={}
        for row in table('carry_detail'):
            if row['case']==case and row['subset']=='all' and row['part']==part:
                s10[case][part].setdefault(row['effect'],{})[row['measure']]=ints(row)+[int(row['positive_groups'])]
examples={}
raw=json.load(open(o/'vocab.json'))
names=[w for x in raw['concepts'] for w in x['labels']]
for r in table('counterexamples'):
    if int(r['id']) not in [1966,1967] or r['path'] not in modes:continue
    group=examples.setdefault(r['case'],{}).setdefault(r['path'],{})
    q=str(int(r['id'])%2)
    group[q]={'text':r['text'],'target':names[int(r['target'])],
      'pred':names[int(r['pred'])],'vals':{names[j]:float(r['label'+str(j)]) for j in [5,4,9,8]}}
    assert max(group[q]['vals'],key=group[q]['vals'].get)==group[q]['pred']
assert names[5]=='painter' and names[9]=='cat'
rows=[]
arms=['base-6000','base-15259','nomix-15259','unet2-15259','full-6000','full-15259','full-30518','latest-15259']
alias={'full-6000':'V6 Mix · 6,000','full-30518':'V6 Mix · 30,518','latest-15259':'V6 Latest · 15,259',**models}
def num(x,places=5):return f'{x:+.{places}f}'.replace('-','−')
for case in arms:
    data={r['measure']:ints(r) for r in table('confirm_effects') if r['case']==case and r['split']=='extra'}
    row='<tr><th scope="row">'+alias[case]+'</th>'
    for k in ['skip8','B8','raw8','src8','F','short0','Q','Light']:
        v,a,b=data[k]
        row+='<td title="95% ['+num(a)+', '+num(b)+']">'+num(v)+'</td>'
    rows.append(row+'</tr>')
payload=dict(panel=s8,query=s10,examples=examples,models=models,paths=modes)
t=Path(__file__).with_name('reading.html').read_text()
t=re.sub(r'%%PLOT:(\w+)%%',lambda m:fig(m[1]),t)
t=t.replace('%%FAMILY%%',''.join(rows)).replace('%%PAYLOAD%%',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
t=t.replace('%%LAB%%','../../../research/small-model-moe/main/explore/1221_loopstudy').replace('%%CODE%%','../../../Projects/small-model-moe/code/1221_loopstudy')
assert '%%' not in t
(d/'index.html').write_text(t)
print(len(t),'characters',len(s8),'model checkpoints',len(modes),'modes',len(rows),'natural comparisons')
