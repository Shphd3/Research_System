"""Make a field-documented table bundle. No raw text, private paths, platform secrets or model weights."""
from figures import *
from bridge import quad
import shutil
G={
'analysis_pc-r1':'activation same_token effects',
'real_results':'pc_verify library source_pairs directions scale_checks qa qa_replicates noise transport finite sham steps steps_grid steps_paired collapse',
'synthetic_results':'syn-r2_arms syn-r2_curves syn-r2_mean syn-r2_seeds paired',
'ntp_results':'test_mean test_arms test_start paired ranks_mean ranks_arms ranks_paired',
'method_results':'newtest_mean newtest_paired newtest_arms newtest_curves newtest_deployment newcheck_mean newcheck_paired',
'mod_results':'test_mean paired test_arms test_curves deployment pick',
'native_results':'pick test_mean test_arms test_start paired test_tokens',
'serve_results':'means runs panels paired cache_summary scale_grid swap_summary swap_checks',
'reviews':'pc2_packs guard_grid guard_fact_groups guard_means guard_paired guard_picks guard_qa_intervals guard_runs qa_summary alpha cancellation repeat_summary syntax_sites syntax_mean syntax_paired positions_s2_mean positions_s3_mean packed_summary packed_stream packed_error packed_cache external_means external_paired external_pick word_panels word_streams word_quality word_timing word_timing_streams verified_groups fe_disagreements'
}
def controls():
    x=review('matrix')
    n=frame('ntp_results','test_arms')
    s=frame('synthetic_results','syn-r2_arms')
    q=real('qa_replicates')
    x.insert(3,'q_model','Qwen3-0.6B-Base L19')
    x.insert(4,'q_measure',x.block.str.lower()+'_proj')
    x.insert(5,'q_event','PopQA+Wikipedia, tail_fit x 32, first target, reversed passages, 1+4 updates')
    x.insert(6,'common_rank',8)
    x.insert(7,'s_model',np.where(x.synthetic.eq('measured'),'2x96 L1, 4 heads','NOT_RUN'))
    x.insert(8,'s_examples',np.where(x.synthetic.eq('measured'),'12 x 16, 42 exceptions, 1024/40960 mixed sentences','NOT_RUN'))
    x.insert(9,'n_data',np.where(x.natural.eq('measured'),'Qwen3-0.6B-Base L19 O, DCLM, validation 32768 targets','NOT_RUN'))
    for j,l in x.iterrows():
        a,b,c=l.common,l.block.lower(),l.rule
        def ci(v,name):
            assert len(v)==4 and np.isfinite(v).all()
            lo,hi=quad(v)
            x.loc[j,name+'_lower']=lo;x.loc[j,name+'_upper']=hi
            x.loc[j,name+'_difference']=np.mean(v)
            x.loc[j,name+'_n_better']=int(np.sum(v<0))
        f=q[(q.block==b)&(q.definition==a)&(q.rule==c)&(q.panel=='reverse')]
        assert len(f)==4
        for key in ['margin0','margin1','margin5','top0','top5']:
            x.loc[j,'q_'+key]=f[key].mean()
        if l.synthetic=='measured':
            p=s[(s.block==b)&(s.definition==a)&(s.form=='split')]
            v=p.pivot(index='seed',columns='mode',values='end_tail')
            ci(v[c]-v.a0,'s')
            sel=p[p['mode']==c]
            x.loc[j,'s_lr']=sel.lr.mean();x.loc[j,'s_parameters']=sel.parameter_count.mean()
            x.loc[j,'s_common_pretrain_tokens']=229376
        if l.natural=='measured':
            p=n[(n.form=='split')&(n.definition==a)]
            v=p.pivot(index='rank',columns='rule',values='all')
            ci(v[c]-v.a0,'n')
            x.loc[j,'n_lr']=p[p.rule==c].lr.mean()
            x.loc[j,'n_parameters']=p[p.rule==c].params.mean()
    assert len(x)==120 and x.q_count.eq(32).all() and x.s_difference.count()==68 and x.n_difference.count()==30
    x.to_csv(TABLES/'matrix.csv',index=False,encoding='utf-8-sig')
    print('matrix',x.shape)
def tables():
    controls()
    G['reviews']+=' '+' '.join(name+'_'+t+'_'+what for t in ['s2','s3']for name,what in [('bypass','means'),('calibration','mean'),('calibration','paired'),('memory','summary'),('memory','paired'),('memory','worlds'),('where','mean'),('where','paired')])
    G['reviews']+=' calibration_s5_mean calibration_s5_paired'
    for g,names in G.items():
        dst=TABLES/g
        dst.mkdir(exist_ok=True)
        for name in names.split():
            src=ROOT/g/(name+'.csv')
            b=src.read_bytes()
            assert b'/data/'not in b and b'/root/'not in b and b'pt-' not in b[:100]
            (dst/src.name).write_bytes(b)
    v=frame('serve_results','swaps').drop(columns=['document','partner'])
    v.to_csv(TABLES/'serve_results/swaps.csv',index=False,encoding='utf-8-sig')
    print('tables',len(list(TABLES.rglob('*.csv'))))
if __name__=='__main__':
    if 'pre' in sys.argv:controls()
    else:tables()
