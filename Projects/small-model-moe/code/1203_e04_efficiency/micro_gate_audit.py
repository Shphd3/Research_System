"""Independent per-batch replay, matched compute, threshold costs, and readable E04 gate checks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from micro_panel import ROOT,SEEDS,read_panel
from micro_gate_policy import OUT,matched_by_batch,hbits
from micro_gate_repair import ARMS,SCORE_BATCH,STEPS
from micro_results import bci,threshold_table,decode_piece
from micro_train import digest
from data_panel import OPTIONS,load_text
from data_generate import Codec,lines


def write_report():
    if not all((OUT/f'{arm}_{s}/complete.json').is_file() for arm in ARMS for s in SEEDS):raise RuntimeError('Six supplementary runs required')
    train=read_panel('train');val=read_panel('val');docs=load_text('val');table=pd.read_csv(OUT/'validation_curves.csv');old=ROOT/'results/micro_pilot'
    val_views={'orig':val,'key_edit':read_panel('val',variant='key_edit')};codec=Codec()
    close=[];audit=[];comparison=[];symbol=[];cases=[];budgets=[]
    for seed in SEEDS:
        roots=[OUT/f'{a}_{seed}' for a in ARMS]
        with np.load(old/f'G5gatebind_{seed}/gate_policy.npz') as z:registered=z['row_ids']
        with np.load(roots[0]/'training_routes.npz') as g,np.load(roots[1]/'training_routes.npz') as n:
            rows=g['rows'];pred=(g['prob']+g['bias'][:,None]).argmax(-1);assert np.array_equal(registered,rows) and np.array_equal(rows,n['rows']) and np.array_equal(pred,g['route'])
            donor=g['route'];random=n['route'];bad=0
            for i in range(STEPS):
                rr=matched_by_batch(donor[i],rows[i],seed,'train',32);bad+=int(np.sum(rr!=random[i]))
            assert bad==0
            tr_load=np.bincount(donor.ravel(),minlength=4);negative_load=np.bincount(random.ravel(),minlength=4)
            nsingle=int((donor.min(1)==donor.max(1)).sum());assert np.array_equal(tr_load,negative_load)
        u0=pd.read_csv(roots[0]/'updates.csv');u1=pd.read_csv(roots[1]/'updates.csv')
        for name in ['inputs','rare','unique_rare','labelled_targets','extra_labels','reference_tokens']:assert np.array_equal(u0[name],u1[name]),name
        re0=pd.read_csv(roots[0]/'references.csv');re1=pd.read_csv(roots[1]/'references.csv');assert len(re0)==len(re1)==41 and np.array_equal(re0.cumulative_reference_prefix_tokens,re1.cumulative_reference_prefix_tokens)
        assert re0.train_eval_reverse_disagreements.sum()==re1.train_eval_reverse_disagreements.sum()==0
        cfg=json.loads((roots[0]/'config.json').read_text());ref_ids=cfg['fit_rows']+cfg['held_out_reference_rows'];extra_rare=int(np.sum(train['frequency'][ref_ids]==1));assert len(set(ref_ids))==len(ref_ids)==384
        same_batches=0;fp_err=0.;bad_fp=rerouted=0
        for file in sorted((roots[0]/'validation').glob('*.npz')):
            with np.load(file) as a,np.load(roots[1]/'validation'/file.name) as b:
                for rec in [a,b]:
                    fp_err=max(fp_err,float(rec['direct_maxerr'].max()));bad_fp+=int(np.sum(rec['pred']!=rec['direct_pred']));rerouted+=int(rec['route_prefix_mismatch'].sum())
                indices=a['row_id'];actual=b['route'];assert np.array_equal(indices,b['row_id'])
                expected=matched_by_batch(a['route'],indices,seed,'gate_norm_validation',SCORE_BATCH);assert np.array_equal(actual,expected)
                same_batches+=int(np.ceil(len(indices)/SCORE_BATCH))
        assert bad_fp==0 and rerouted==0
        audit.append(dict(seed=seed,original_row_order_exact=True,train_rows=len(registered)*32,training_batches_reproduced=STEPS,deterministic_gate_replay_errors=0,
                 negative_replay_errors=bad,validation_exact_load_batches=same_batches,fp32_disagreements=bad_fp,fp32_maxerr=fp_err,prefix_route_disagreements=rerouted,
                 cumulative_train_entropy=hbits(donor.ravel()),whole_batch_single_leaf=nsingle,extra_train_ref_tokens=int(re0.iloc[-1].cumulative_reference_prefix_tokens),
                 additional_unlabeled_rare_ref_exposures=41*extra_rare,unique_unlabeled_rare_reference=extra_rare,**{f'leaf{i}':int(x) for i,x in enumerate(tr_load)}))
        for arm,p in zip(ARMS,roots):
            cfg=json.loads((p/'config.json').read_text());cert=json.loads((p/'complete.json').read_text());assert digest(p/'model.pt')==cert['weights_sha256'];r=pd.read_csv(p/'references.csv').set_index('step');u=pd.read_csv(p/'updates.csv').set_index('step')
            for step,d in r.iterrows():
                entity_tokens=int(u.at[step,'inputs']) if step else 0;rare=int(u.at[step,'rare']) if step else 0;seen=int(u.at[step,'unique_rare']) if step else 0;refs=int(d.cumulative_reference_prefix_tokens)
                budgets.append(dict(arm=arm,seed=seed,step=step,rare=rare,unique_rare=seen,entity_input_tokens=entity_tokens,unlabeled_reference_tokens=refs,prefix_tokens=entity_tokens+refs,
                    extra_rare_ref_exposures=(step//50+1)*extra_rare))
            full=table[(table.arm==arm)&(table.seed==seed)&(table.family==-1)&(table.group=='all')].sort_values('step');final=full.iloc[-1];rare_final=table[(table.arm==arm)&(table.seed==seed)&(table.family==-1)&(table.group=='rare')&(table.step==2000)].iloc[0]
            close.append(dict(arm=arm,seed=seed,active=cfg['capacity']['active'],entity_train_tokens=cert['entity_tokens'],supervised_tokens=2*2000*32,training_role_labels=cert['extra_role_labels'],
                       additional_reference_tokens=cert['extra_reference_tokens'],validation_n=int(final.n),rare_n=int(rare_final.n),entropy_min_all_41=full.entropy_bits.min(),count_entropy_gt_1_5=int((full.entropy_bits>1.5).sum()),
                 entropy=final.entropy_bits,rare_dual=rare_final.dual,rare_unrestricted=rare_final.full_vocab_dual,rule_selectivity=final.rule_selectivity,**{f'leaf{i}':int(final[f'leaf{i}']) for i in range(4)}))
        for i in [int(np.flatnonzero((val['family_id']==f)&(val['frequency']==1))[0]) for f in range(4)]:
            doc=docs[i];f=int(val['family_id'][i]);rec=dict(seed=seed,id=doc['id'],row_id=i,family=f,question=doc['question'],gold_u=doc['u'])
            for arm,p in zip(ARMS,roots):
                for view in ('orig','key_edit'):
                    with np.load(p/'validation'/f'2000_{view}.npz') as z:
                        assert z['row_id'][i]==i;score=z['scores_four'][i].astype(float);pr=np.exp(score-score.max());pr/=pr.sum()
                        source='\n'.join([*lines(doc,view),'Question: '+doc['question'],'Answer:']);v=val_views[view]
                        assert np.array_equal(codec.ids(source),v['input_ids'][i,:v['lengths'][i]])
                        name=f'{arm}_{view}';rec.update({name+'_route':int(z['route'][i]),name+'_generated_u':decode_piece(z['u_pred'][i]),name+'_y':decode_piece(z['vocab_pred'][i]),name+'_p4':float(pr[z['gold'][i]]),view+'_gold_y':OPTIONS[f][z['gold'][i]],view+'_dossier':source})
            cases.append(rec)
    cdf=pd.DataFrame(close);cdf.to_csv(OUT/'audited_deployment.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'replay_and_compute.csv',index=False);pd.DataFrame(cases).to_csv(OUT/'validation_cases.csv',index=False)
    B=pd.DataFrame(budgets);B.to_csv(OUT/'exposure_account.csv',index=False)
    costs=table.merge(B,on=['arm','seed','step'],validate='many_to_one').assign(scope='val');obs,ci=threshold_table(costs);obs.to_csv(OUT/'rare075_observations.csv',index=False);ci.to_csv(OUT/'rare075_cost_ratios.csv',index=False)
    raw=[]
    for s in SEEDS:
        f=next((f for f in [OUT/f'fixed_bias_cuda_{s}',OUT/f'fixed_bias_cpu_{s}'] if (f/'complete.json').is_file()),None)
        if f:
            raw.append(pd.read_csv(f/'scores.csv'));rep=pd.read_csv(f/'representation.csv').set_index('scope').loc['orig'];symbol.append(dict(seed=s,dev=f.name.split('_')[-2],**rep.to_dict()))
    if len(raw)==3:
        tr=pd.concat(raw);tr.to_csv(OUT/'frozen_bias_scores.csv',index=False);pd.DataFrame(symbol).to_csv(OUT/'frozen_probability_resolution.csv',index=False)
        for (band,limit),a in tr[tr.family>=0].groupby(['group','mode']):
            a=a.sort_values(['seed','family'])
            for key in ['dual','orig','rule_selectivity']:
                result=bci(a[key].to_numpy().reshape(3,4));comparison.append(dict(group=band,mode=limit,metric=key,mean=result[0],lo=result[1],hi=result[2]))
        pd.DataFrame(comparison).to_csv(OUT/'frozen_bias_ci.csv',index=False)
    P=pd.read_csv(OUT/'paired_ci.csv');text=['# 训练参考能否恢复微型自动门控的四叶分流','',
        '原8维门控读取的是 L5 残差流在即将产生第一个中间实体时的最后一个前缀词元。三种子的2,048个原验证输入各不相同，旧门控的 tanh 几乎饱和，随后四个选叶概率只剩极少数取值。','',
        '| 种子 | 2,048个原向量 → tanh向量 → 概率向量 | 最大同概率的题数 | 仅改偏置可达到的熵上界 | 固定 / 训练参考重校准后的验证熵 |','|---|---|---:|---:|---:|']
    for s in SEEDS:
        f=next(f for f in [OUT/f'fixed_bias_cuda_{s}',OUT/f'fixed_bias_cpu_{s}'] if (f/'policy_gate.json').is_file());rec=pd.read_csv(f/'representation.csv').set_index('scope').loc['orig'];h=json.loads((f/'policy_gate.json').read_text())['entropy']['orig'];text.append(f"| {s} | {int(rec.unique_input_rows)} → {int(rec.unique_hidden8)} → {int(rec.unique_prob4)} | {int(rec.max_identical_probability_count)} | {rec.deterministic_bias_entropy_upper:.4f} | {h['fixed']:.4f} / {h['train_calibrated']:.4f} |")
    if len(raw)==3:
        check=pd.concat(raw)
        rare=check[(check.group=='rare')&(check.family==-1)].pivot(index='seed',columns='mode',values='dual')
        renders=[]
        for mode in ('original','bias_only','bias_only_random'):
            renders.append('、'.join(str(int(round(512*x))) for x in rare[mode]))
        devices='、'.join(dict.fromkeys(x['dev'].upper() for x in symbol))
        text+=['',f'冻结偏置补充复核使用{devices}的BF16网关概率，再固定该选择进行答案前向与FP32最终投影。旧H100留存的16个固定见证前缀在各自种子内也产生相同四维概率。三个种子各512个稀有对的双对整数依次为：原偏置 {renders[0]}，重校准 {renders[1]}，同叶负载随机 {renders[2]}。']
    text+=['','补充训练保留原2,000步、32题批大小、同一8维网络、相同的绑定监督和17,628,448个每题活跃参数。路由输入按单词元进行层归一化，再用无标签训练参考的逐坐标均值和标准差校准。FP32的8维非线性打分和训练参考偏置用于训练与部署。每50步用分开的256个训练前缀估计统计量、用128个训练前缀校验熵。实测的监督词元、额外无标签读取和标签数均逐次记账。','',
          '| 种子、组 | 原验证2,048题部署熵 | 41次检查超过1.5 | 稀有原改双对（512题） | 同族跨问法减异族同叶率 |','|---|---:|---:|---:|---:|']
    for z in cdf.itertuples():text.append(f'| {z.seed} {z.arm} | {z.entropy:.4f} | {z.count_entropy_gt_1_5}/41 | {z.rare_dual*100:.2f}% | {z.rule_selectivity*100:.2f} pp |')
    for metric in ('dual','rule_selectivity'):
        v=P[(P.arm=='G5-G6')&(P.step==2000)&(P.group=='rare')&(P.metric==metric)].iloc[0];name='稀有关键编辑双对' if metric=='dual' else '跨问法的族选择性';text+=['',f'自动门控相对同负载随机的{name}差 {v["mean"]*100:+.2f} pp，配对95%区间 [{v.lo*100:+.2f}, {v.hi*100:+.2f}]。']
    for z in ci[ci.measure.isin(['rare','prefix_tokens'])].itertuples():
        nm='稀有监督曝光' if z.measure=='rare' else '全部输入词元（含训练参考）';text.append(f'两组稀有双对首次达到75%时，随机组÷自动门控组的{nm}成本倍率为 {z.lower:.3f}，95%区间 [{z.ci_lower:.3f}, {z.ci_upper:.3f}]。')
    text+=['','六个模型的评估均使用历史验证档案。每份正式新盲面板的21组结果单独保存。补充计算能够回答参考归一化与打分精度这套改动能否恢复部署分流，几项改动各自的贡献仍待独立消融。','',
         '[确定性与逐批负载复核](replay_and_compute.csv) · [训练与参考词元](exposure_account.csv) · [配对区间](paired_ci.csv) · [四族逐题生成结果](validation_cases.csv) · [完整部署数据](audited_deployment.csv)']
    (OUT/'gate_repair_cn.md').write_text('\n'.join(text)+'\n');print('G5 and matched G6 verified on historical validation only',flush=True)

if __name__=='__main__':write_report()
