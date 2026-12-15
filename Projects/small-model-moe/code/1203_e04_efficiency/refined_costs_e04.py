"""Compute paired costs on the extra per-update observations, preserving skipped steps."""
import numpy as np
import pandas as pd
from thresholds import bootstrap_indices, crossing, quantile_bounds, ratio_bounds
from paired_efficiency import ARMS, SEEDS, COMPARISONS, UNITS, OUT

def analyze():
    folder=OUT/'qwen'
    table=pd.read_csv(folder/'refined_per_update_family_counts.csv')
    budgets=pd.read_csv(folder/'refined_wiki_certificates.csv')
    si,fi,_=bootstrap_indices()
    samples=list(zip(np.vstack((np.arange(3),si)),np.vstack((np.arange(4),fi))))
    groups={};lines=[];ratios=[]
    for arm in ARMS:
        rows=table[table.arm==arm].copy()
        steps=np.sort(rows.step.unique())
        rows=rows.set_index(['seed','family','step']).sort_index()
        assert rows.index.is_unique and len(rows)==len(SEEDS)*4*len(steps)
        y=(rows['both']/rows.n).to_numpy().reshape(len(SEEDS),4,len(steps))
        budgets_arm=budgets[budgets.arm==arm].groupby('step').at_budget.agg(['all','count'])
        for unit in UNITS:
            cost=rows[unit].to_numpy().reshape(len(SEEDS),4,len(steps))[:,0]
            draws=[crossing(steps,cost[seed].mean(0),y[seed[:,None],family[None,:],:].mean((0,1))) for seed,family in samples]
            groups[arm,unit]=draws
            point=draws[0]
            covering=point.observed and np.array_equal(steps[steps<=point.step],np.arange(point.step+1))
            cert=bool(point.observed and point.step in budgets_arm.index and budgets_arm.loc[point.step,'count']==3 and budgets_arm.loc[point.step,'all'])
            low,hi=quantile_bounds([x.cost for x in draws[1:]],[x.cost if x.observed else np.inf for x in draws[1:]])
            lines.append(dict(arm=arm,unit=unit,first_measured_step=point.step,observed=point.observed,cost=point.cost,
                lo95=low,hi95=hi,all_integer_steps_to_crossing=covering,wiki_and_entropy_for_all_at_crossing=cert,
                first_covered_updates=int(np.setdiff1d(np.arange(int(steps[-1])+2),steps)[0])-1,
                observed_updates=len(steps),censored_draws=sum(not x.observed for x in draws[1:])))
    for ctrl,prop in COMPARISONS:
        for unit in UNITS:
            cs,ps=groups[ctrl,unit],groups[prop,unit]
            rr=[ratio_bounds(a,b) for a,b in zip(cs,ps)]
            lo,hi=quantile_bounds([r[0] for r in rr[1:]],[r[1] for r in rr[1:]])
            ratios.append(dict(control=ctrl,proposed=prop,unit=unit,observed=cs[0].observed and ps[0].observed,
                lower=rr[0][0],upper=rr[0][1],lo95=lo,hi95=hi,
                both_censored=sum(not a.observed and not b.observed for a,b in zip(cs[1:],ps[1:]))))
    pd.DataFrame(lines).to_csv(OUT/'qwen_refined_first_costs.csv',index=False)
    pd.DataFrame(ratios).to_csv(OUT/'qwen_refined_ratios.csv',index=False)

if __name__=='__main__':analyze()
