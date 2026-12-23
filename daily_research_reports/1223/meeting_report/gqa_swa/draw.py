"""Run at the root of Research_System. A teaching example using a three-token window."""
import json
from pathlib import Path
out=Path(__file__).resolve().parent
src=Path('Projects/small_model/users/HengjieCao/code/loop/v8_v9')
cfg=json.loads((src/'results_v8/W4_8k_W512_bs32_lr18.json').read_text())['cfg']
assert (cfg['n_heads'],cfg['n_kv_heads'],cfg['swa_window'])==(16,4,512)
assert cfg['kv_refresh_loops']==[1,2,4,6] and cfg['swa_loops']==[0,1,2,3,5,6,7,8]
words='Alice put a key in the red box'.split()
ink='#122f4c';mid='#405970';navy='#124d96';blue='#e8f2fd';teal='#006556';mint='#e4f6f0';light='#edf1f4'
parts=['''<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GQA groups query heads. Sliding attention limits visible tokens." viewBox="0 0 970 538" width="970" height="538"><defs><marker id="arr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#405970"/></marker></defs><rect width="970" height="538" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">''']
def text(x,y,t,sz=18,c=ink,b=400,align='middle',id=''):
 parts.append(f'<text x="{x}" y="{y}" text-anchor="{"middle" if align=="middle" else "start"}" font-size="{sz}" font-weight="{b}" fill="{c}"'+(f' id="{id}"' if id else '')+f'>{t}</text>')
def box(x,y,w,h,f,s='none',i=''):
 parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{f}" stroke="{s}" stroke-width="1.5"'+(f' id="{i}"' if i else '')+'/>')
text(23,35,'1    GQA groups query heads',24,ink,700,'left')
text(946-140,34,'16 query heads / 4 KV heads',17,mid,500)
for g in range(4):
 x=24+233*g
 for r in range(4):
  j=g*4+r+1;px=x+56*r
  box(px,56,51,36,navy if j==5 else blue,navy,'qh'+str(j))
  text(px+25.5,80,'Q'+str(j),17,'white' if j==5 else navy,700,id='qt'+str(j))
  parts.append(f'<path d="M {px+25.5} 92 V105 H{x+109.5}" stroke="{mid}" fill="none" stroke-width="1.7"/>')
 parts.append(f'<path d="M{x+109.5} 105V121" stroke="{mid}" stroke-width="1.7" marker-end="url(#arr)"/>')
 box(x+21,124,177,42,navy if g==1 else blue,navy,'kv'+str(g+1))
 text(x+109.5,151,'KV head '+str(g+1),19,'white' if g==1 else navy,700,id='kt'+str(g+1))
text(24,199,'Q5 uses KV head 2 in both local and global attention.',18,navy,600,'left','explain')
parts.append('<path d="M24 219 H945" stroke="#becdda" stroke-width="1.3"/>')
text(23,255,'2    The window limits visible positions',24,ink,700,'left')
text(818,254,'Example window = 3',18,mid,500,id='window')
for i in range(8):
 x=214+92*i
 text(x+42,294,str(i+1),17,mid)
for a,(pos,local) in enumerate([(7,1),(8,1),(8,0)]):
 y=308+57*a
 text(25,y+30,('SWA' if local else 'Global')+'  /  pos. '+str(pos),18,ink,600,'left','row'+str(a))
 for j,w in enumerate(words,1):
  current=j==pos
  on=j<=pos and (not local or pos-j<3)
  future=j>pos; x=214+92*(j-1)
  box(x,y,84,45,teal if current else mint if on else light,teal if on else 'none',f'b{a}_{j}')
  text(x+42,y+29,w,18,'white' if current else teal if on else '#52647a',700 if on else 400,id=f't{a}_{j}')
for x,f,s,t in [(25,teal,teal,'Current position'),(280,mint,teal,'Visible history'),(524,light,'none','Masked')]:
 box(x,492,25,21,f,s)
 text(x+35,509,t,17,mid,500,'left')
text(817,509,'Illustrative tokenization',16,mid,400)
svg=''.join(parts)+'</g></svg>'
(out/'gqa_swa.svg').write_text(svg)
s="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GQA 和 SWA 各管什么？</title>
<style>*{box-sizing:border-box}body{margin:0;font:17px/1.65 system-ui,sans-serif;color:#15314c}main{max-width:1040px;margin:auto;padding:14px 20px}h1{font-size:clamp(21px,3vw,28px);margin:2px 0}p{margin:8px 0}form:not([hidden]){background:#eef5fb;padding:10px 16px;border-radius:12px;display:flex;gap:10px 20px;flex-wrap:wrap;align-items:center}button,select{border:1px solid #a9bed4;color:#124d96;background:white;border-radius:6px;padding:4px 10px;font:inherit}input{vertical-align:middle;width:115px}figure{margin:8px 0;overflow:auto}svg{width:100%;height:auto;min-width:750px;display:block}output{background:#e4f6f0;padding:9px 14px;display:block;border-left:4px solid #006556}small{color:#405970}@media(max-width:560px){main{padding:12px}body{font-size:16px}}</style>
<main><h1>GQA 决定用哪组 KV，SWA 决定能看哪些位置</h1><p>先把 Q5 换成 Q6，再换到 Q9，看蓝色标记。然后移动当前位置或调大窗口，看绿色区域。窄屏可横向滑图。</p>
<form hidden><label>查询头 <select id="q">OPTIONS</select></label><label>当前位置 <input type="range" min="2" max="8" id="p" value="8"><b id="pos">8</b></label><label>窗口 <input type="range" min="1" max="8" id="w" value="3"><b id="win">3</b></label><button type="reset">复原</button></form>
<figure>FIGURE</figure><output>Q5 使用第 2 组 KV。看 box 时，滑动窗口允许直接读 the red box，全局层还能读 Alice 和 key。</output>
<p>上图每个头号代表一个查询头。组内的头各算各的注意力权重。下图前两行展示相邻两个位置，第三行把第二行的窗口放开。深绿色为当前位置，浅绿为可见历史，灰色为被遮住的词。颜色没有表示注意力大小。</p>
<small>逐词演示用 8 个位置。恒杰 V8.1 W512 实际使用 16 个查询头、4 个 KV 头，L8 可见最近 512 个位置，L9 可见整个因果前缀。两层均读 L6 的 K、融合值及初始 V。来源为 W4_8k_W512_bs32_lr18.json 与 model_v8.py 的掩码和注意力实现。</small></main>
<script>
const el=id=>document.getElementById(id), form=document.querySelector('form'),words='Alice put a key in the red box'.split(' ');
function draw(){
let q=+el('q').value,p=+el('p').value,w=+el('w').value,k=Math.ceil(q/4);
el('pos').textContent=p;el('win').textContent=w;
for(let [a,b,n,m] of [['qh','qt',16,q],['kv','kt',4,k]])for(let i=1;i<=n;i++){el(a+i).setAttribute('fill',i===m?'#124d96':'#e8f2fd');el(b+i).setAttribute('fill',i===m?'white':'#124d96')}
el('explain').textContent='Q'+q+' uses KV head '+k+' in both local and global attention.';
el('window').textContent='Example window = '+w;
for(let r=0;r<3;r++){
 let t=r===0?p-1:p;el('row'+r).textContent=(r===2?'Global':'SWA')+'  /  pos. '+t;
 for(let j=1;j<=8;j++){
 const a=el('b'+r+'_'+j),b=el('t'+r+'_'+j),v=j<=t&&(r===2||t-j<w);
 a.setAttribute('fill',j===t?'#006556':v?'#e4f6f0':'#edf1f4');a.setAttribute('stroke',v?'#006556':'none');
 b.setAttribute('fill',j===t?'white':v?'#006556':'#52647a');b.setAttribute('font-weight',v?'700':'400');
 }}
document.querySelector('output').textContent='Q'+q+' 使用第 '+k+' 组 KV。读到 '+words[p-1]+' 时，滑窗可直读「'+words.slice(Math.max(0,p-w),p).join(' ')+'」，全局可直读「'+words.slice(0,p).join(' ')+'」。'
}
form.hidden=false;form.oninput=draw;form.onchange=draw;form.onreset=()=>setTimeout(draw,0);draw()
</script></html>"""
opts=''.join(f'<option value="{j}"'+(' selected' if j==5 else '')+f'>Q{j}</option>' for j in range(1,17))
(out/'index.html').write_text(s.replace('OPTIONS',opts).replace('FIGURE',svg))
