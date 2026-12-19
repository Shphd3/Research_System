"""Paired held-out worlds. Training examples and repeated prompts do not count as independent fits."""
import sys,csv
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from universal import *
HOME=ROOT/'synthetic_structure'
TAIL=('x1','x2','x4','x8','x16')

def table(tag):
    folder=HOME/tag
    report=read(folder/'manifest.json')
    assert report['id']=='um1217_'+tag
    check_files(folder,report['files'])
    cfg=read(folder/'config.json')
    inp=HOME/'inputs'/cfg['data']
    assert cfg['digest']==sha(inp/'manifest.json') and cfg['reader']==sha(HOME/'inputs/ss_reader/manifest.json')
    task={r['w']:r for r in read(inp/'manifest.json')['records']}
    rows=[]
    for r in report['records']:
        p=folder/'train'/r['name']
        a=read(p/'metrics.json');h=read(p/'config.json')
        assert h['w']==r['w'] and h['mode']==r['mode'] and h['cell']==r['cell']
        assert h['stream']==task[h['w']]['train'] and h['target']==task[h['w']]['targets'][h['cell']]
        assert a['step']==448 and a['tokens']==448*128 and a['sha']==r['sha']
        e=a['eval'];q=e['x16'];y=e['review']
        assert q['old_n']==8192 and q['seen_n']==6144 and q['zero_n']==2048
        v=dict(mode=h['mode'],cell=h['cell'],world=h['w'],reader=h['reader'],seed=h['seed'],tag=tag,
               start=a['start'],train=h['stream'],target=h['target'],lr=h['train']['lr'],
               pre=e['old']['old'],auc=np.mean([e[k]['seen'] for k in TAIL]),auc_nll=np.mean([e[k]['seen_nll'] for k in TAIL]),
               post_seen=q['seen'],post_zero=q['zero'],zero_nll=q['zero_nll'],
               kept_old=q['old'],old_risk=q['old_risk'],old_lost=q['old_lost'],old_was_right=q['old_was_right'],
               old_pair_risk=q['old_pair_lost']/q['old_pair_was_right'],old_pair_lost=q['old_pair_lost'],
               old_pair_was_right=q['old_pair_was_right'],review_seen=y['seen'],review_zero=y['zero'],
               review_seen_loss=y['seen_risk'],review_zero_loss=y.get('zero_risk',np.nan),
               wall=a['wall'],seconds=a['updates'],tps=a['tokens']/a['updates'],**a['budget'])
        for key in ['seen','zero','zero_base','zero_modify','seen_base','seen_modify']:
            for k in TAIL+('review',):
                if key in e[k]:v[key+'_'+k]=e[k][key]
        rows.append(v)
    return rows,cfg
def write(f,x):
    with f.open('x') as fd:
        w=csv.DictWriter(fd,fieldnames=list(x[0]))
        w.writeheader();w.writerows(x)

def run(label,*names):
    rows=[];cfgs={}
    for t in names:
        x,y=table(t);rows+=x;cfgs[t]=y
    assert len({cfgs[t]['digest'] for t in names})==1
    W=sorted({a['world'] for a in rows});A=sorted({a['mode'] for a in rows})
    M={k:[] for k in ('pre','auc','auc_nll','post_seen','post_zero','zero_nll','old_risk','old_pair_risk',
                        'review_seen','review_zero','review_seen_loss','tps')}
    M.update({k:[] for k in rows[0] if k.startswith(('zero_','seen_')) and k!='zero_nll'})
    cells=['c0n0','c0n1','c1n0','c1n1']
    book={(a['mode'],a['cell'],a['world']):a for a in rows}
    assert len(book)==len(rows)==len(W)*4*len(A)
    for w in W:
        for key in ['start','train','reader','total','linear_mac_executed','activated_hidden','seed','lr']:
            assert len({r[key] for r in rows if r['world']==w})==1,key
        for c in cells:
            assert len({book[m,c,w]['target'] for m in A})==1
    B=np.random.default_rng(171217).integers(0,len(W),size=(10000,len(W)))
    def summarize(v):
        q=v[B].mean(1)
        return dict(mean=float(np.mean(v)),lo=float(np.quantile(q,.025)),hi=float(np.quantile(q,.975)),
                    positive=int((v>0).sum()),negative=int((v<0).sum()),n=len(W),worlds=json.dumps(v.tolist()))
    data=[];summary=[];contrasts=[]
    for k in M:
        vs={m:{c:np.array([book[m,c,w][k] for w in W]) for c in cells} for m in A}
        for m,x in vs.items():
            x['N']=.5*(x['c0n1']-x['c0n0']+x['c1n1']-x['c1n0'])
            x['C']=.5*(x['c1n0']-x['c0n0']+x['c1n1']-x['c0n1'])
            x['CN']=x['c1n1']-x['c1n0']-x['c0n1']+x['c0n0']
            for c,v in x.items():summary.append(dict(mode=m,condition=c,metric=k,**summarize(v)))
        for m in A:
            for f in ['flat0','flat','all_residual','shared','nested','h50','st']:
                if f not in A or f==m:continue
                for c in vs[m]:
                    if c!='c1n1' and k not in ('post_zero','auc','zero_modify_x16','zero_base_x16','old_risk','review_seen'):continue
                    contrasts.append(dict(mode=m,ref=f,condition=c,metric=k,**summarize(vs[m][c]-vs[f][c])))
    out=HOME/'transfer'/label
    out.mkdir(parents=True)
    for n,v in [('worlds',rows),('summary',summary),('paired',contrasts)]:write(out/(n+'.csv'),v)
    shutil.copy(Path(__file__),out/'paired.py')
    seal(out,dict(src={k:sha(HOME/k/'manifest.json') for k in names},worlds=W,
            note='8 generated tasks do not constitute 8 independent reader trainings. Paired bootstrap by task.'))
    for k in A:
        print(k,*[f"{r['mean']:.5f}" for r in summary if r['mode']==k and r['condition']=='c1n1'
                  and r['metric'] in ['pre','auc','post_zero','old_risk','review_seen']])
if __name__=='__main__':run(*sys.argv[1:])

