"""Build one self-contained HTML and its measured data in the dated research directory."""
import json, shutil, sys, html
from pathlib import Path
from inputs import ROOT
from reduce import aggregate

def build(folder,dest,title):
    d=aggregate(folder)
    dest.mkdir(parents=True,exist_ok=True)
    for key in ('rows','curves','weights','kv','contrasts'):
        shutil.copyfile(folder/(key+'.csv'),dest/(key+'.csv'))
    meta=json.loads((folder/'meta.json').read_text())
    def row(p,b):
        records=sorted([r for r in d['rows'] if r['panel']==p and r['block']==b and
                               not r['layer'] and r['tolerance']==.01],key=lambda r:r['loop'])
        vals=['≤16' if r['stable']==16 else str(r['stable']) for r in records]
        return '<tr><th>'+b+'</th>'+''.join('<td>'+v+'</td>' for v in vals)+'</tr>'
    page=Path(__file__).with_name('report.html.in').read_text()
    for p in 'AB':
        page=page.replace('@'+p+'ROWS@',''.join(row(p,b) for b in 'QKVO'))
        page=page.replace('@'+p+'BASE@',format(d['baseline'][p],'.4f'))
    sample={r['layer']:r['delta'] for r in d['curves'] if r['panel']=='A' and r['rank']==16 and r['loop']==4 and r['block']=='K'}
    page=page.replace('@ONE@',format(sample[12],'.4f')).replace('@ALL@',format(sample[0],'.4f'))
    page=page.replace('@COUNT@',str(sum(sample[i]<=.01 for i in range(1,25))))
    at512={r['layer']:r['delta'] for r in d['curves'] if r['panel']=='A' and r['rank']==512 and r['loop']==4 and r['block']=='K'}
    v,i=max((a,i) for i,a in at512.items() if i)
    bars=''
    for label,value,color in [(f'单层最大值 · 第 {i} 层',v,'#174971'),('24 层同时截断',at512[0],'#b86015')]:
        bars+=f'<div style="margin:12px 0 4px">{label}　<b>{value:.5f}</b></div>'
        bars+=f'<div style="background:#edf2f6;height:17px;position:relative"><div style="width:{value/.035*100:.3f}%;height:17px;background:{color}"></div><div style="position:absolute;border-left:2px dashed #132e45;top:-4px;bottom:-4px;left:28.5714%"></div></div>'
    page=page.replace('@BARS@',bars)
    page=page.replace('@TITLE@',html.escape(title)).replace('@HASH@',meta['model'][:16])
    page=page.replace('@DATA@',json.dumps(d,allow_nan=False,separators=(',',':')))
    (dest/'index.html').write_text(page)
if __name__=='__main__':build(ROOT/sys.argv[1],Path(sys.argv[2]),sys.argv[3])
