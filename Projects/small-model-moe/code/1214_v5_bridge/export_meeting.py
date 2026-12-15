"""A curated, portable selection. Sources and plots remain reproducible from their owners."""
import numpy as np,pandas as pd,json,sys,math,os,torch
from pathlib import Path
import hashlib
from scipy.special import expit
from natural_stream import WORK,sha,dump,fcsv
SYS=Path(os.environ['SYS'])
DEST=SYS/'daily_research_reports/1214/meeting_report/v5'
FILES=DEST/'data'
def table(k):return pd.read_csv(WORK/(k+'.csv'))
def save(key,frame):
    if not isinstance(frame,pd.DataFrame):frame=pd.DataFrame(frame)
    frame.to_csv(FILES/(key+'.csv'),index=False,float_format='%.10g',lineterminator='\n')
def jsonl(n,values):
    filename=FILES/(n+'.jsonl')
    with open(filename,'w') as f:
        for v in values:f.write(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n')
    assert len([json.loads(s) for s in filename.open()])==len(values)
def export_samples():
    # First panel is teacher probabilities, second is the exact structure used for integration over random codes.
    a=WORK/'cards1';inp=json.load(open(a/'input.json'))['rows']
    assert sha(a/'features.pt')==json.load(open(a/'verified.json'))['cache']
    z=torch.load(a/'features.pt',map_location='cpu',weights_only=False)['features']['logit'].double().numpy()
    assert len(z)==len(inp)==len({x['prompt'] for x in inp})==768
    b=[];H4=sum(1./k for k in range(1,5))
    for i,r in enumerate(inp):
        kind=r['kind'];j=r['job'];rank=r['group']
        p=expit(z[i]) if not kind else expit(r['beta']*r['z'])
        weight=.8 if not kind else .1/(j+1)/H4
        b.append(dict(id=i,partition=r['split'],prompt=r['prompt'],group=rank,task=['姓氏','忽略参考姓氏','同职业按姓氏'][kind],
          semantic_color='红' if r['z']==1 else '蓝',p_red=float(p),p_blue=float(1.-p),probability_source='冻结模型' if not kind else '已知标签分布',
          group_probability=weight,within_group_weight=1/sum(t['group']==rank and t['split']==r['split'] for t in inp)))
    assert all(abs(sum(r['group_probability']*r['within_group_weight'] for r in b if r['partition']==k)-1)<1.e-9 for k in ['train','dev','test'])
    jsonl('badge-768',b)
    texts=json.load(open(WORK/'field2/texts.json'))
    panel=np.load(WORK/'wordsFit1/test_cases.npz');u=[];H=sum(1./i for i in range(1,13))
    for i,(qid,rid,y,k,p) in enumerate(zip(*(panel[t] for t in ('qid','rid','y','k','p')))):
        r=texts[768+800+int(qid)]
        assert r['split']=='test' and r['rule']==k
        lines=[texts[384+int(t)]['text'] for t in rid]
        freq=.95 if k==0 else .025/(p+1)/H
        u.append(dict(id=i,query=r['text'],records=lines,correct_index=int(y)+1,task=['只看姓氏','只看职业','两个条件'][k],job=r['job'],
            cluster=int(0 if k==0 else 1+(k-1)*12+p),group_probability=freq))
        assert all(texts[384+int(t)]['split']=='test' for t in rid)
        a0=(panel['rec_s'][i]==panel['s'][i]);b0=(panel['rec_p'][i]==panel['p'][i])
        selected=[a0,b0,a0&b0][k]
        assert selected.sum()==1 and selected[y]
    jsonl('roster-2560',u)
    sample=[u[i] for i in [0,1024,1024+12*64]]
    jsonl('roster-three',sample)
    print('records reconstructed',len(u),len(b))
    for r in sample:print(r['query'],r['correct_index'],r['records'][r['correct_index']-1])
def static():
    t=table('stats2/overlap')
    t=t[(t.relation=='all')&(t['mode']!='mean_share')].copy()
    save('overlap',t)
    avg=table('stats2/a0_avg');avg=avg[avg.relation=='all']
    ranks=t[t.model.str.startswith('a0')].groupby(['objective','ref','rank','mode','block']).kappa.mean().reset_index()
    save('a0-by-rank',ranks)
    save('a0-rank8',avg[avg['mode'].isin(['mean_grad','event'])].assign(lo=lambda x:x.lo.where(x['mode']=='event'),hi=lambda x:x.hi.where(x['mode']=='event')))
    for stem in ['leave_one','mean_vs_each','rho','dclm_noise','dclm_behavior','units','words_k']:save(stem.replace('_','-'),table('aggregated1/'+stem))
    for stem in ['example_choices','example_proj']:save(stem.replace('_','-'),table('aggregated1/'+stem))
    z=table('stats2/A');save('reading-A',z[z.relation=='all'])
    save('per-relation-transfer',table('stats2/cross'))
    save('word-frequency',table('stream/frequency'))
    save('word-contrast',table('stream_stats/behavior'))
    save('word-overlap',table('stream_stats/kappa'))
    save('batch-projections',table('stream_grad2/B8192/moments'))
    save('position-value',table('local_results/geometry'))
    save('candidate-mask',table('local_results/masks'))
    save('position-precision',table('precision1/summary'))
    save('value-pool',table('pool1/summary').sort_values(['model','layer']))
    ans=table('stats2/answer');save('fact-probes',ans[ans.subset=='all'])
    save('after64',table('replay_results/pooled'))
    save('after64-relations',table('replay_results/at64'))
    x=table('replay_results/dynamics');save('replay',x[(x.target=='all')&(x.eta==.0002)])
    for key in ['effects','projected']:save('update-'+key,table('replay_results/'+key))
    x=table('aggregated1/mean_vs_each')
    print(x[(x['ref']=='qa')&(x.objective=='nll')&(x.block=='QKV')][['model','layer','kappa_avg','kappa_each']].to_string(index=False))
def theory():
    for name,key in [('v1','v1'),('v5_local','step90')]:save(key,table('analytic1/'+name))
    for name,key in [('v5_flow','flow'),('v5_recovery','retention-theory')]:
        v=pd.concat([table('analytic'+str(i)+'/'+name) for i in (1,2,3)])
        save(key,v)
    F=table('finite_results/summary');save('v5-contrasts',F)
    # V5 section 7.7 supplies seven thresholds. The remaining thresholds come from the long report, Appendix.
    e=[.020,.015,.0125,.010,.009,.008,.0075,.007,.006,.005,.004,.003,.002,.001]
    doc=pd.DataFrame(dict(eps=e,source=['V5 §7.7' if x in [.02,.0125,.01,.008,.006,.005,.002] else '长文附录' for x in e],
        doc_D_steps=[41602,50807.5,55791.5,60927.5,63097.5,65432.5,66724.5,68222,71301.5,75254.5,79978,86821,98505.5,128033.5],
        doc_M_steps=[1518,1715,1821,2000.5,2134,2474,2635.5,2965.5,13690.5]+[None]*5,
        doc_M=[27.51,29.74,30.66,30.10,29.57,26.49,25.32,23.01,5.21]+[None]*5,
        doc_M_n=[32]*9+[7,0,0,0,0],doc_Vhalf=[28.57,31.15,32.29,33.03,33.07,33.15,33.27,33.40,33.50,33.02,30.70,25.01,None,None],doc_Vhalf_n=[32]*12+[1,0]))
    for k,tag,m in [('first','M','first'),('all','M','start'),('Vhalf','Vhalf','start'),('QKhalf','QKhalf','start'),('onlyQK','QKonly','start'),('onlyV','Vonly','start'),('confirm','M','confirm')]:
        v=F[(F.control=='D')&(F.arm==tag)&(F.measure==m)]
        assert len(v)==14
        names=['eps','ratio','pass_n','ta','tb','ci_med_lo','ci_med_hi','control_n']
        doc=doc.merge(v[names].rename(columns={a:k+'_'+a for a in names[1:]}),on='eps',validate='1:1')
    save('v5-thresholds',doc)
    save('v5-late',table('attr1/summary'))
    save('v5-individual',table('finite_results/per_seed'))
def mixed(v):
    r='mixed_results/' if v==1 else 'mixed2_results/'
    for f,k in [('curve','endpoints'),('summary','sensitivity'),('diff','paired'),('gates','trials')]:save('qa'+str(v)+'-'+k,table(r+f))
    save('qa'+str(v)+'-dev',table('mixed'+str(v)+'/search'))
def words(fixed):
    key='wordsFixed1' if fixed else 'wordsFit1'
    stem='roster-fixed-' if fixed else 'roster-sentence-'
    for tag,k in [('rates','pass'),('summary','scores'),('initial','drop')]:save(stem+k,table(key+'_stats/'+tag))
    save(stem+'transfer',table(key+'_transfer/transfer'))
    if (WORK/(key+'_stats')/'matched.csv').exists():save(stem+'paired',table(key+'_stats/matched'))
    tm=table(key+'_stats/detail')
    save(stem+'by-cluster',tm.groupby(['tag','group'])[['count','zero','risk0','end100','mass','top1']].mean().reset_index())
    save(stem+'selection',table(key+'/search'))
    warm=[]
    for row in json.load(open(WORK/'wordsWarm1/result.json'))['all']:
        z=row['accepted'] or {}
        warm.append(dict(rep=row['rep'],steps=row['steps'],top_max=row['max_accuracy'],min_risk=row['min_risk'],passed=bool(z),step=z.get('step'),lr=z.get('lr'),risk=z.get('common'),top=z.get('top1')))
    save('roster-start',warm)
def cards():
    for k in ['summary','rates','per_group']:save('badge-'+k.replace('_','-'),table('cards_results/'+k))
    save('badge-dev',table('cardsFit1/search'))
    save('badge-retain',pd.concat([table('cardsGeo'+str(n)+'/retention').assign(radius=s) for n,s in enumerate([.001,.00025,.004],1)]))
    save('badge-overlap',table('cardsGeo1/overlap'));save('badge-transfer',table('cardsGeo1/rho'))
def extended():
    for k in ['summary','rates','paired','trials']:save('badge-long-'+k,table('long_results/'+k))
if __name__=='__main__':
    if sys.argv[1]=='base':static();theory();mixed(1);words(False);cards();export_samples()
    if sys.argv[1]=='extension':mixed(2)
    if sys.argv[1]=='fixed':words(True)
    if sys.argv[1]=='long':extended()
