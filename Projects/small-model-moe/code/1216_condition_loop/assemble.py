"""Assemble a local report. All values, switches and chart source data travel with the file."""
from pathlib import Path
from html import escape as esc
import json,sys,re,hashlib
import markdown,base64,gzip
P=Path(__file__).resolve().parent
def read_json(f):return json.loads(f.read_text())
def build(dst):
    svg={};csv={}
    tables={e:read_json(dst/'data'/f'table_{e}.json') for e in ['e11','e13','e15'] if (dst/'data'/f'table_{e}.json').exists()}
    rules={e:read_json(dst/'data'/f'rules_{e}.json') for e in ['e05','e06','native','rotated'] if (dst/'data'/f'rules_{e}.json').exists()}
    tables={k:v for k,v in tables.items() if 'code_branch' in v['worlds'][0]['queries'][0].get('switch',{})}
    def fig(m):
        alt,stem=m.groups()
        root=dst/'figures'
        txt=(root/(stem+'.svg')).read_text().strip()
        svg[stem]=txt;csv[stem]=(root/(stem+'.csv')).read_text()
        btns=''.join(f'<button type="button" data-art="{stem}" data-kind="{kind}" aria-label="保存{esc(alt)}的{kind}">{kind}</button>' for kind in ['SVG','CSV'])
        return f'<figure><div class="fig" tabindex="0" aria-label="{esc(alt)}">{txt}</div><figcaption><span>{esc(alt)}</span><span class="art-buttons">{btns}</span></figcaption></figure>'

    filedata={}
    anchors={'report.md':'report','brief.md':'talk','audit.md':'audit','index.html':'talk'}
    def offline_link(x):
        tag,p=x.groups()
        if p in ['index.html#'+n for n in ['phase','failure','words','change','rules']]:
            return f'<a href="#{p.split("#")[1]}">{esc(tag)}</a>'
        if p in anchors:
            return f'<a href="#{anchors[p]}">{esc(tag)}</a>'
        if not p.startswith(('data/','figures/')) or not p.endswith(('.csv','.json')):
            return tag
        path=dst/p
        if not path.is_file():
            if '--partial' in sys.argv:return tag
            raise FileNotFoundError(p)
        key=path.name
        if p.startswith('figures/'):
            return f'<button type="button" data-art="{path.stem}" data-kind="CSV">{esc(tag)}</button>'
        if p.startswith(('data/rules_','data/table_')):
            field,exp=path.stem.split('_',1)
            if exp in rules or exp in tables:
                filedata[key]={'direct':['rules' if field=='rules' else 'tables',exp]}
            else:return tag
        else:
            filedata[key]={'content':base64.b64encode(gzip.compress(path.read_bytes(),mtime=0)).decode('ascii')}
        return f'<button type="button" data-sheet="{esc(key)}">{esc(tag)}</button>'
    def page(stem):
        s=(dst/(stem+'.md')).read_text()
        s=re.sub(r'^# .*\n','',s).strip()
        s=re.sub(r'<!--(.*?)-->',r'',s,flags=re.S)
        s=re.sub(r'^.*<!-- files-only -->.*$','',s,flags=re.M)
        # Local standalone files are listed by name, while chart exports are fully embedded.
        s=re.sub(r'(?<!!)\[([^\]]+)\]\((?!#)([^)]+)\)',offline_link,s)
        s=re.sub(r'^!\[(.*?)\]\(figures/([a-zA-Z0-9_]+)\.(?:png|svg)\)\s*$',lambda m:'\n\n<figure>'+m[2]+'|||'+m[1]+'</figure>\n\n',s,flags=re.M)
        s=markdown.markdown(s,extensions=['tables','sane_lists','fenced_code'])
        s=re.sub(r'<figure>([a-zA-Z0-9_]+)\|\|\|([^<]+)</figure>',lambda m:fig(re.fullmatch(r'(.*)::(.+)',m[2]+'::'+m[1])),s)
        s=s.replace('<table>','<div class="tabler"><table>').replace('</table>','</table></div>')
        assert 'src="' not in s and '.svg)' not in s
        return s
    body=(P/'meeting.html').read_text()
    for k,stem in [('BRIEF','brief'),('REPORT','report'),('AUDIT','audit')]:
        body=body.replace('@@'+k+'@@',page(stem))
    if rules:
        ex=rules['e05']['rules'][0]
        static_rule=f'<p>常规句　{ex["regular"]}</p><p>例外句　{ex["template"]}</p><p>其他规则的逐轮查看需要本地脚本。汇总结果见报告。</p>'
    else:static_rule=''
    if tables:
        ex=tables['e11']['worlds'][0]
        static_word='<p>'+esc(' '.join(r['sentence'] for r in ex['records']))+'</p><table><thead><tr><th>提问</th><th>真实口令</th><th>模型</th></tr></thead><tbody>'+''.join(f'<tr><td>{q["question"]}</td><td>{q["answer"]}</td><td>{q["prediction"]}</td></tr>' for k in [0,1,8,9] for q in [ex['queries'][k]])+'</tbody></table>'
    else:static_word=''
    changes=read_json(dst/'data'/'changes.json') if (dst/'data'/'changes.json').exists() else None
    import csv as tab
    def numbers(row):
        for k,v in row.items():
            try:row[k]=int(v) if v.isdecimal() else float(v)
            except ValueError:pass
        return row
    cases={}
    for name in ['mix','tokens','batches','timeline']:
        sheet=dst/'data'/('step_'+name+'.csv')
        if not sheet.is_file(): continue
        with sheet.open() as stream:cases[name]=[numbers(d) for d in tab.DictReader(stream)]
    packet=dict(failure=cases,tables=tables,rules=rules,changes=changes,phase=read_json(dst/'data/phase_examples.json') if (dst/'data/phase_examples.json').exists() else None,svg=svg,csv=csv,filedata=filedata)
    data=json.dumps(packet,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    body=body.replace('@@STATICWORD@@',static_word).replace('@@STATICRULE@@',static_rule).replace('@@DATA@@',data).replace('@@PROGRAM@@',(P/'meeting.js').read_text())
    assert '@@' not in body
    assert not re.findall(r'(?:src|href)="(?!#)',body)
    (dst/'index.html').write_text(body)
    print('embedded',len(svg),'charts',len(tables),'password datasets',len(rules),'town datasets, bytes',len(body.encode()))
if __name__=='__main__':build(Path(sys.argv[1]))
