"""Nominally complete evaluation deck, compact for transparent example-level reporting."""
from reports21 import *
from tasks import labels,enc
CN_LEVEL=[['数学','物理'],['代数','微积分','经典力学','电磁学'],['矩阵分析','多项式理论','极限','积分','耦合振动','刚体转动','静电','电磁感应']]
def compact():
    data=[x for x in readset('questions') if x['fold']=='hold']
    assert len(data)==512
    item={};trial=[]
    for i,x in enumerate(data):
        f=int(x['fam']);gidx=x['leaf'];sty=x['style']
        if f not in item:
            q=[]
            for g in range(3):
                label,neg=labels(gidx,g)
                pos=gidx>>(2-g)
                q.append([CN_LEVEL[g][pos],CN_LEVEL[g][pos^1],label,neg,len(enc('\nPossible topics: '+label+' or '+neg+'.'))])
            item[f]={'y':q,'texts':[],'d':{}}
        item[f]['texts'].append(x['stem'])
        assert sty==len(item[f]['texts'])-1
    rows=table('each')
    for x in rows:
        f=int(x['fam']);w=int(x['style']);k=x['step'];t=int(x['level'])-1;kind=x['mode']
        u=item[f]['d'].setdefault(k,{}).setdefault(kind,[[None]*3 for _ in range(2)])
        assert u[w][t] is None
        u[w][t]=[round(num(x,z),6) if x[z] else None for z in ['L4','L5','native','stem5_only','outside5_only','L4_pos1','L4_pos2','L5_pos1','L5_pos2','prompt4_only','b2','b5']]
    assert len(item)==256 and len(rows)==256*3*2*2*len(tim())
    for f,v in item.items():
        assert len(v['texts'])==2
        for k,t in v['d'].items():
            assert set(t)=={'plain','fill'}
            for m,a in t.items():
                assert all(s is not None for w in a for s in w)
    for a in ['base','full','l5','l8','unet2','nomix']:
        for s in STE[a]:
            if not p0path(a,s).exists():continue
            z=np.load(p0path(a,s))
            mat=(z['lp'][:,0]-z['lp'][:,1]).reshape(512,3,2).mean(-1)
            for i,x in enumerate(data):
                if x['fam'] not in (8,136,264,392):continue
                orient=1 if x['leaf'] in (0,4) else -1
                trial.append(dict(model=a,step=s,fam=x['fam'],style=x['style'],stem=x['stem'],label=labels(x['leaf'],1)[0],gold_margin=mat[i,1],left_margin=orient*mat[i,1]))
    writecsv('pair_sample.csv',trial)
    writecsv('test_stems.csv',data)
    return item
def trajectory():
    result={}
    for a,ss in STE.items():
        records=[]
        for s in ss:
            if not p0path(a,s).is_file():continue
            q=[s,130944*s,int(num(realp(a,s),'correct'))]
            for g in [1,2,3]:
                v=p0(a,s,g)
                q.append([int(512*num(v)),gated(a,s,g),*[round(100*num(p0(a,s,g,'plain',w),'l95'),3) for w in ['A','B']],int(num(row('order',model=a,step=s,level=g,cond='two_orders'),'count'))])
                variants={}
                for nm,mode,paired in [('rank','plain',True),('shuffle','shuffle',True),('nocue','nocue',False),('code','code',False)]:
                    if not sel('p0_semantics',model=a,step=s,level=g,mode=mode,style='avg'):continue
                    key='pair_' if paired else ''
                    full=p0(a,s,g,mode)
                    z=([num(p0(a,s,g,mode,w),key+'l95') for w in ['A','B']])
                    vals=[num(full,key+'mean')*(256 if paired else 512),min(z)>.5,*[round(100*b,3) for b in z]]
                    if nm=='rank':
                        check=sel('pair_cells',model=a,step=s,level=g,measure='ordering')
                        if check:assert num(check[0],'count')==vals[0]
                    variants[nm]=vals
                q[-1].append(variants)
            records.append(q)
        result[a]=records
    return result
def add_example():
    rows=sel('pair_sample',model='base',step=6000)
    assert len(rows)==8
    assert sum(num(r,'gold_margin')>0 for r in rows)==4
    assert np.isclose(num(rows[0],'left_margin'),1.6112,atol=.00005)
    print('verified first pair',rows[0]['stem'],rows[2]['stem'])
if __name__=='__main__':
    data=compact();states=trajectory();add_example()
    print('families',len(data),'timepoints',sum(map(len,states.values())))
    print('first sample',data[8]['y'])
