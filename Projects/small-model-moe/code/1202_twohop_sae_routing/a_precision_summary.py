"""Distinguish changing the BF16 evaluation batch from changing only the FP32 output operator."""
import csv
import numpy as np
from a_report import paired_ci,write_csv
from a_data import OUT,Dataset,ANSWERS,DIGITS
from a_stage2 import SEEDS,ARMS


def main():
    table=Dataset("test");combo=table.d["combo"];rare=table.d["freq"]==1
    summaries=[];differing=[];metrics=[];arm_hits={}
    for arm in ("A1",*ARMS):
        choices=DIGITS if arm=="A1" else ANSWERS
        big_hits=[];small_hits=[];full128=[];full32=[]
        for seed in SEEDS:
            left=OUT/"same_hidden_vocab"/str(seed);right=OUT/"fp32_dense_recheck"/str(seed)
            x=dict(np.load(left/(arm+"_d0_orig.npz")));y=dict(np.load(right/(arm+"_d0_orig.npz")))
            assert np.array_equal(x['base_id'],y['base_id']) and np.array_equal(x['gold'],y['truth'])
            large=x['dense_four'];small=y['four_dense'];gold=x['gold']
            p=choices[large.argmax(1)];r=choices[small.argmax(1)];ids=np.flatnonzero(p!=r)
            big_hits.append(p==gold);small_hits.append(r==gold)
            full128.append(x['top_full']==gold);full32.append(y['top_full']==gold)
            summaries.append(dict(arm=arm,seed=seed,changed=int(len(ids)),n=len(gold),accuracy_128=float((p==gold).mean()),
                                  accuracy_32=float((r==gold).mean()),rare_128=float((p[rare]==gold[rare]).mean()),rare_32=float((r[rare]==gold[rare]).mean()),
                                  rare_changed=int((p[rare]!=r[rare]).sum()),argmax_same_hidden=int((large.argmax(1)==x['selected_four'].argmax(1)).sum()),
                                  argmax_archived_equal=int((large.argmax(1)==x['archived_four'].argmax(1)).sum())))
            for i in ids:
                differing.append(dict(arm=arm,seed=seed,base_id=int(i),combo=int(combo[i]),gold_token=int(gold[i]),
                                      batch128_token=int(p[i]),batch32_token=int(r[i]),
                                      dense128_logits=" ".join(f"{v:.7f}" for v in large[i]),
                                      dense32_logits=" ".join(f"{v:.7f}" for v in small[i])))
        mats=[np.stack(h).astype(float) for h in [big_hits,small_hits,full128,full32]]
        arm_hits[arm]=mats
        for name,v in zip(("four_batch128","four_batch32","full_vocab_batch128","full_vocab_batch32"),mats):
            for level,mask in (("all",None),("rare",rare)):
                e,lo,hi=paired_ci(v,combo,mask); metrics.append(dict(arm=arm,measure=name,frequency=level,estimate=e,ci_low=lo,ci_high=hi))
        for level,mask in (("all",None),("rare",rare)):
            e,lo,hi=paired_ci(mats[1]-mats[0],combo,mask)
            metrics.append(dict(arm=arm,measure="four_batch32_minus_128",frequency=level,estimate=e,ci_low=lo,ci_high=hi))
    for batch,idx in ((128,0),(32,1)):
        for b in ('readout','vocab_readout','random'):
            e,lo,hi=paired_ci(arm_hits['oracle'][idx]-arm_hits[b][idx],combo,rare)
            metrics.append(dict(arm=f'oracle_minus_{b}',measure=f'dense_four_batch{batch}',frequency='rare',estimate=e,ci_low=lo,ci_high=hi))
    write_csv(OUT/'batch_sensitivity_by_seed.csv',summaries)
    write_csv(OUT/'batch_sensitivity_differing_rows.csv',differing)
    write_csv(OUT/'fp32_sensitivity_paired.csv',metrics)
    all_rows=[]
    for s in SEEDS:
        with (OUT/'same_hidden_vocab'/str(s)/'metrics.csv').open() as f:all_rows.extend(csv.DictReader(f))
    write_csv(OUT/'same_hidden_vocab_checks.csv',all_rows)
    ties=[]
    for row in all_rows:
        if int(row['same_hidden_four_vs_dense_different'])==0:continue
        name=row['arm'];seed=int(row['seed']);panel=row['panel']
        d=dict(np.load(OUT/'same_hidden_vocab'/str(seed)/(name+'_'+panel+'.npz')))
        a=d['selected_four'];b=d['dense_four'];choices=DIGITS if name=='A1' else ANSWERS
        for i in np.flatnonzero(a.argmax(1)!=b.argmax(1)):
            ties.append(dict(seed=seed,arm=name,panel=panel,base_id=int(d['base_id'][i]),gold=int(d['gold'][i]),
                       four_row_pred=int(choices[a[i].argmax()]),dense_pred=int(choices[b[i].argmax()]),
                       four_row_logits=' '.join(f'{v:.8f}' for v in a[i]),dense_logits=' '.join(f'{v:.8f}' for v in b[i])))
    write_csv(OUT/'same_hidden_rounding_rows.csv',ties)
    def total(k):return sum(int(r[k]) for r in all_rows)
    lines=["# FP32 词表与批大小复核","",
           f"固定原批大小和相同最终隐藏状态时，在 {total('n'):,} 次逐题复核中四选一排序首位有 {total('same_hidden_four_vs_dense_different')} 次因改用全词表 FP32 投影而改变；两种算子的最大绝对候选分差为 {max(float(r['same_hidden_four_vs_dense_max_abs']) for r in all_rows):.8f}。这里含每模型/种子 4,096 道原题及编辑、距离抽查，行数跨模型重复。",
           f"用原分批重新前向时，四行 FP32 投影与原归档四选结果有 {total('original_batch_four_vs_archived_different')} 行不同。","","在 4,096 道原题上，两次均投影到整个词表。另将 BF16 主干前向的批大小从 128 改为 32，重新比较预先定义的四个候选。"]
    for r in metrics:
        if r['arm']=='oracle_minus_vocab_readout':
            lines.append(f"- {r['measure']}，稀有题 Q/V 减最终读出差为 {100*r['estimate']:+.2f} pp，95% 区间 [{100*r['ci_low']:+.2f}, {100*r['ci_high']:+.2f}]。")
    (OUT/'fp32_recheck_cn.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
