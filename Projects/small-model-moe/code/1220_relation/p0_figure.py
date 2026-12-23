"""One-hop diagnostics from the registered P0 metrics. No new inference."""
import json,sys
from pathlib import Path
root,dst=map(Path,sys.argv[1:])
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 430" role="img" aria-labelledby="label"><title id="label">One-hop responses to swapping the two prizes</title><rect width="1040" height="430" fill="white"/><g font-family="Arial,sans-serif" fill="#183249">']
def text(x,y,t,sz=18,anchor='start',weight=400,color='#183249'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{sz}" font-weight="{weight}" fill="{color}">{t}</text>')
text(30,42,'Does the answer follow the prize when the two prizes swap?',27,weight=700)
text(30,77,'V6-d384  /  Step 30,518  /  Full model  /  768 paired questions per row',19)
colors=['#b8cce1','#007768','#bf5727']
for x,c,name in zip((30,316,600),colors,['Same choice','Both correct','Both incorrect']):
    svg.append(f'<rect x="{x}" y="103" width="22" height="18" rx="2" fill="{c}"/>')
    text(x+32,119,name,18)
text(970,159,'Both correct',17,'end',600)
i=0
for style,template in enumerate(('Repeated','Reworded')):
    for arm,model in [('full','Mix'),('latest','Latest')]:
        c=json.loads((root/f'{arm}.json').read_text())['cells'][f'style{style}_k1']
        assert c['tie_rate']['num']==0
        edge=c['edges']['c']
        f=edge['flip_rate']['num']; n=edge['both_correct']['num']
        counts=[768-f,n,f-n]
        y=188+i*52+style*10
        text(30,y+6,template,18);text(145,y+6,model,18,weight=600)
        x=233
        for num,color in zip(counts,colors):
            w=600*num/768
            svg.append(f'<rect x="{x}" y="{y-16}" width="{w}" height="32" fill="{color}"/>')
            x+=w
        text(250,y+6,f'{counts[0]} unchanged',17)
        text(970,y+6,f'{n}  ({n/768:.1%})',18,'end',600,colors[1])
        i+=1
text(30,410,'The correct choice switches in every pair. An unchanged answer earns one hit out of two.',18)
svg.append('</g></svg>')
dst.write_text(''.join(svg))
