"""Explain E01 and E05 using saved gradient inner products only. No model calls."""
from pathlib import Path
import csv, os, json, numpy as np
here=Path(__file__).parent
data=here.parent/'meeting_report/v5/data'
root=Path(os.environ.get("EXPERIMENTS_ROOT","/data/250010109/MoE_Router/experiments"))
counts=json.loads((root/'1210_common_tail_attention_overlap/panel/manifest.json').read_text())['weight_counts']
w=np.asarray(list(counts.values()),float)
w/=w.sum()
def read(name):
    with (data/name).open() as f: return list(csv.DictReader(f))
source={(r['model'],r['ref'],r['block']):r for r in read('mean-vs-each.csv') if r['objective']=='nll'}
out=[]
for name in ['a0_05b','a0_19b','a0_37b']:
    path=root/'1214_v5_bridge/static2'/name
    rows=[json.loads(l) for l in (path/'rows.jsonl').read_text().splitlines()]
    def get(kind,split):
        return [j for j,r in enumerate(rows) if r['kind']==kind and r['split']==split]
    t=get('qa','tail_eval')
    assert len(t)==160 and len({rows[i]['fact'] for i in t})==80
    assert all(rows[i]['fact']==rows[j]['fact'] and {rows[i]['order'],rows[j]['order']}=={0,1} for i,j in zip(t[::2],t[1::2]))
    M=np.array([[float(rows[i]['stratum']==k)/40 for i in t] for k in counts])
    assert np.allclose(M.sum(axis=1),1)
    def aggregate(G):
        # Entity-level trace after averaging each fact's two presentation orders.
        pairs=G.reshape(80,2,80,2).mean(axis=(1,3))
        return np.array([w@(M@G.diagonal()),w@(M@pairs.diagonal().repeat(2)),w@(M@G@M.T).diagonal()])
    with np.load(path/'L7/grams.npz') as gram:
        for block in ('Q','K','V','QKV'):
            g=sum(gram[b].astype(float) for b in block)
            total=aggregate(g[np.ix_(t,t)])
            for ref in ('qa','copy'):
                c=get(ref,'common_fit')
                assert len(c)==128 and not ({rows[i]['fact'] for i in t}&{rows[i]['fact'] for i in c})
                values,U=np.linalg.eigh(g[np.ix_(c,c)])
                p=(g[np.ix_(t,c)]@U[:,-8:])/np.sqrt(values[-8:])
                projected=aggregate(p@p.T)
                a=source[name,ref,block]
                for k,s in [(0,'each'),(2,'avg')]:
                    for op,arr in [('total',total),('projected',projected)]:
                        assert np.isclose(arr[k],float(a[op+'_'+s]),rtol=1e-7)
                for i,mode in enumerate(['per_prompt','per_fact','per_relation']):
                    x,y=projected[i],total[i]
                    out.append(dict(model=name,layer=7,block=block,reference=ref,mode=mode,projected=x,other=y-x,total=y,share=x/y))
with (here/'by-unit.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(out)
z=[a for a in out if a['model']=='a0_37b' and a['block']=='QKV' and a['reference']=='qa']
for ref in ['qa','copy']:
    v=[a['share'] for a in out if a['block']=='QKV' and a['reference']==ref]
    print(ref,np.array(v).reshape(3,3).mean(0)*100)
print(z)
def retained(key):return z[-1][key]/z[0][key]
print('within-fact share of discarded energy',(z[0]['total']-z[1]['total'])/(z[0]['total']-z[2]['total']))
ink='#102e3a';green='#006b62';muted='#486270';pale='#cfdee7'
parts=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640" width="1280" height="640" role="img" aria-labelledby="ttl d">
<title id="ttl">先平均梯度，为什么重叠率会升高？</title>
<desc id="d">同一检查点、同一批评价题与同一组热门问答参照。比较逐题、每条事实和每类关系三种汇总方式。深绿色长度表示投影能量。整条表示总能量。绝对量减少，占比却上升。</desc>
<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}</style>
<rect width="1280" height="640" fill="#fffefa"/>''']
def tx(x,y,s,size=24,c=ink,b=400,end='start'):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{b}" text-anchor="{end}">{s}</text>')
def box(x,y,w,h,c):
    parts.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>')
tx(42,58,'同一批题，平均以后剩下了什么？',39,b=700)
tx(1236,53,'A0  ·  第 7 层  ·  联合 QKV',23,green,600,'end')
tx(44,106,'已训练 370 亿词元。固定 160 道低热度问答，固定 128 道热门参照，仅改变平均的范围。',24,muted)
box(264,141,23,23,green);tx(299,162,'落在热门问答前 8 个方向的能量',22,c=green,b=600)
box(653,141,23,23,pale);tx(688,162,'其他能量',22,c=muted)
tx(1017,162,'总能量',22,muted,500,'end')
tx(1236,162,'重叠率',22,muted,500,'end')
box(42,183,1194,2,'#d2dfe0')
for i,(a,title,sub) in enumerate(zip(z,['逐题计算','同一事实先平均','同类关系先平均'],['160 个题面','80 条事实','4 种关系'])):
    y=208+i*118
    tx(44,y+26,title,25,ink,700)
    tx(44,y+59,sub,21,muted)
    k=625/z[0]['total']
    box(264,y,a['total']*k,63,pale)
    box(264,y,a['projected']*k,63,green)
    tx(264+a['projected']*k/2,y+40,f"{a['projected']:.2f}",21,'white',600,'middle')
    tx(1017,y+42,f"{a['total']:.2f}",29,ink,600,'end')
    tx(1236,y+43,f"{a['share']:.2%}",35,green,700,'end')
    if i<2:box(42,y+90,1194,1,'#e0e9ea')
box(42,535,1194,2,'#d2dfe0')
tx(44,578,f"从第一行到第三行，绿色部分保留了 {retained('projected'):.2%}，整条只保留了 {retained('total'):.2%}。",28,ink,700)
tx(44,618,'三行使用同一长度刻度。能量取梯度各元素的平方和，按原四类关系加权。重叠率等于绿色占整条的比例。',20,muted)
(here/'same-questions.svg').write_text('\n'.join(parts+['</svg>']))
