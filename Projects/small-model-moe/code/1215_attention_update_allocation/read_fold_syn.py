"""Cost and quality decisions on held-out wordings. No setting is selected on the held-out worlds."""
from read_s2 import read,ROOT,boot
import pandas as pd,numpy as np
import sys
OUT=ROOT/'reviews'
def save(x,n):x.to_csv(OUT/(n+'.csv'),index=False,encoding='utf-8-sig')
def parse(source,tag):
    path=ROOT/source/tag
    assert (path/'DONE').is_file()
    data=[]
    for f in sorted(path.glob('seed*/*/*/record.json')):
        z=read(f)
        assert len(z['rows'])==12
        data+=z['rows']
    d=pd.DataFrame(data)
    assert len(d)==int((path/'DONE').read_text())
    assert d[d['mode']=='all'].precision.max()<.001
    assert not d.duplicated(['seed','style','arm','mode']).any()
    if tag=='s5':
        e=pd.read_csv(OUT/'syntax_arms.csv')
        eligible=set(e[e.ok].seed)
        d['ok']=d.seed.isin(eligible)
    else:d['ok']=True
    save(d,'bypass_'+tag+'_runs')
    out=[];pairs=[]
    for (style,k),a in d[d.ok].groupby(['style','arm']):
        full=a[a['mode']=='full'].set_index('seed')
        top=a[a['mode']=='top1'].set_index('seed')
        for mode,t in a.groupby('mode'):
            g=t.set_index('seed')
            row={key:val for key,val in g.mean(numeric_only=True).items()}
            de=g['tail']-full['tail']
            slim=g['tail']-top['tail']
            row.update(dict(style=style,key=k,mode=mode,count=len(g),vs_top=slim.mean(),better_top=int((slim<0).sum()),
                       d_tail=de.mean(),lo=boot(de)['lo'],hi=boot(de)['hi'],d_old=(g.old-full.old).mean(),d_gen=(g.general-full.general).mean(),
                       d_acc=(g.macro_acc-full.macro_acc).mean(),d_new=(g.unseen-full.unseen).mean()))
            out.append(row)
            for name in ('full','merge','mean','top1','norm50','rand50','conf50'):
                if mode==name:continue
                c=a[a['mode']==name].set_index('seed')
                for x in ['tail','unseen','old','general','cost','weighted']:
                    pairs.append(dict(style=style,key=k,mode=mode,against=name,metric=x,**boot(g[x]-c[x])))
    u=pd.DataFrame(out)
    save(u,'bypass_'+tag+'_means');save(pd.DataFrame(pairs),'bypass_'+tag+'_pairs')
    print(tag,'n',len(data),'max precision',d.precision.max(),'cache',d.cached.max(),d.flip.sum(),d.test_count.sum())
    print(u.query("key=='value' and (style=='normal' or mode=='fit50')")[['style','mode','cost','weighted','tail','d_tail','d_new','d_old','d_gen','vs_top','better_top']].round(6).to_string(index=False))
if __name__=='__main__':parse(sys.argv[1],sys.argv[2])
