"""Fit positive rank curves to discovery covariance spectra and validate on held-out documents."""

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from render import OUT, PANEL, SITES, BLUE, GREY

SOURCE = PANEL/'full_spectrum_fit'
OUTPUT = OUT/'full_spectrum_fit'

MODEL_NAMES = {
    'power':'Power law',
    'exponential':'Exponential',
    'shifted_power':'Shifted power',
    'stretched_exponential':'Stretched exponential',
    'broken_power':'Broken power',
    'edge_power':'Power with finite edge',
    'broken_edge':'Broken power with finite edge',
}


def specifications(rank, y):
    log_rank=np.log(rank)
    normalized=rank/rank[-1]
    edge=np.log1p(-(rank-.5)/rank[-1])
    a=float(y[0])
    # Break exponent 2 keeps the transition smooth with an interpretable break rank.
    def broken(p):
        a,alpha,beta,knee=p[:4]
        bend=np.logaddexp(0,2*(log_rank-knee))/2
        return a-alpha*log_rank-(beta-alpha)*bend
    return [
        ('power',lambda p:p[0]-p[1]*log_rank,[a,1],[-100,0],[100,20]),
        ('exponential',lambda p:p[0]-p[1]*normalized,[a,5],[-100,0],[100,200]),
        ('shifted_power',lambda p:p[0]-p[1]*np.log(rank+np.exp(p[2])),
         [a,1,0],[-100,0,-9],[100,20,12]),
        ('stretched_exponential',lambda p:p[0]-p[1]*normalized**p[2],
         [a,5,.6],[-100,0,.02],[100,200,15]),
        ('broken_power',broken,[a,1,2,4],[-100,0,0,0],[100,20,20,np.log(rank[-1])]),
        ('edge_power',lambda p:p[0]-p[1]*np.log(rank+np.exp(p[2]))+p[3]*edge,
         [a,1,0,1],[-100,0,-9,0],[100,20,12,15]),
        ('broken_edge',lambda p:broken(p)+p[4]*edge,
         [a,1,2,4,1],[-100,0,0,0,0],[100,20,20,np.log(rank[-1]),15]),
    ]


def readable_params(name,p):
    keys={
        'power':('log_A','alpha'), 'exponential':('log_A','rate'),
        'shifted_power':('log_A','alpha','log_shift'),
        'stretched_exponential':('log_A','rate','stretch'),
        'broken_power':('log_A','alpha','beta','log_break'),
        'edge_power':('log_A','alpha','log_shift','edge_gamma'),
        'broken_edge':('log_A','alpha','beta','log_break','edge_gamma'),
    }
    d={k:float(v) for k,v in zip(keys[name],p)}
    d['A']=float(np.exp(d['log_A']))
    for key in ('shift','break'):
        if 'log_'+key in d:
            d[key]=float(np.exp(d['log_'+key]))
    return d


def fit_all(train,test):
    parameters, metrics, curve_rows=[],[],[]
    for (layer,site),g in train.groupby(['layer','site'],sort=True):
        observed=test[(test.layer==layer)&(test.site==site)].sort_values('rank')
        g=g.sort_values('rank')
        r=g['rank'].to_numpy()
        assert np.array_equal(r,observed['rank'].to_numpy())
        fit_rank=int(g.positive_resolved.sum())
        test_rank=int(observed.positive_resolved.sum())
        checked=min(fit_rank,test_rank)
        r=r[:fit_rank]
        y=np.log(g.eigenvalue.to_numpy()[:fit_rank])
        truth=observed.eigenvalue.to_numpy()[:checked]
        z=np.log(truth)
        observed_share=np.cumsum(truth)/observed.eigenvalue.clip(lower=0).sum()
        assert len(z)>1792 and g.positive_resolved.to_numpy()[:fit_rank].all()
        for name, fn, initial, low, high in specifications(r,y):
            starts=[initial]
            if name in ('broken_power','broken_edge'):
                starts.extend([initial[:3]+[break_rank]+initial[4:] for break_rank in (1,6)])
            best=min((least_squares(lambda p:fn(p)-y,x,bounds=(low,high),
                                    ftol=1e-11,gtol=1e-10,max_nfev=600) for x in starts),key=lambda fit:fit.cost)
            assert best.success, (layer,site,name,best.message)
            forecast=fn(best.x)
            error=forecast[:checked]-z
            implied=np.exp(forecast)
            share=np.cumsum(implied[:checked])/implied.sum()
            metrics.append(dict(layer=layer,site=site,model=name,parameters=len(best.x),
                fit_log_rmse=np.sqrt(np.mean((forecast-y)**2)),heldout_log_rmse=np.sqrt(np.mean(error**2)),
                head_log_rmse=np.sqrt(np.mean(error[:32]**2)),body_log_rmse=np.sqrt(np.mean(error[32:1792]**2)),
                tail_log_rmse=np.sqrt(np.mean(error[1792:]**2)),
                fit_positive_rank=fit_rank,heldout_positive_rank=test_rank,
                top8_share_fit=share[7],top8_share_observed=observed_share[7],
                top8_share_error=share[7]-observed_share[7],max_variance_share_error=np.max(np.abs(share-observed_share))))
            parameters.append(dict(layer=int(layer),site=site,model=name,parameters=readable_params(name,best.x)))
            curve_rows.append(pd.DataFrame(dict(layer=layer,site=site,rank=r,model=name,fit=implied,
                                                discovery=np.exp(y),heldout=observed.eigenvalue.to_numpy()[:fit_rank])))
    return pd.DataFrame(metrics),parameters,pd.concat(curve_rows,ignore_index=True)


def render(curves, metrics):
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42})
    for (layer,site), block in curves.groupby(['layer','site']):
        scores=metrics[(metrics.layer==layer)&(metrics.site==site)].sort_values('heldout_log_rmse')
        winner=scores.iloc[0]
        best=block[block.model==winner.model]
        base=block[block.model=='power']
        fig,ax=plt.subplots(figsize=(7.3,4.4),layout='constrained')
        fig.get_layout_engine().set(h_pad=.10,w_pad=.10)
        title=f'Covariance spectrum · L{layer:02d} {SITES[site]}'
        ax.set_title(title,fontsize=13,weight='semibold')
        ax.loglog(best['rank'],best.heldout.clip(lower=0).replace(0,np.nan),color='#20242b',lw=2.0,
                  label='Held-out covariance')
        ax.loglog(best['rank'],best.fit,color=BLUE,lw=1.8,ls='--',label=f'{MODEL_NAMES[winner.model]} fit')
        if winner.model!='power':
            ax.loglog(base['rank'],base.fit,color='#ad5523',lw=1.4,ls=':',label='Single power-law fit')
        ax.set(xlabel='Eigenvalue rank (descending)',ylabel='Covariance eigenvalue')
        ax.grid(alpha=.22,color=GREY)
        ax.spines[['right','top']].set_visible(False)
        ax.legend(frameon=False,fontsize=8.5)
        fig.supxlabel(f'Fit on discovery documents · held-out log RMSE {winner.heldout_log_rmse:.3f}',
                      fontsize=8,color=GREY)
        target=OUTPUT/f'L{layer:02d}_{site}_fit'
        fig.savefig(target.with_suffix('.pdf'),metadata={'Title':title})
        fig.savefig(target.with_suffix('.png'),dpi=350,facecolor='white')
        plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    train=pd.read_csv(SOURCE/'fit_spectrum.csv')
    test=pd.read_csv(SOURCE/'heldout_spectrum.csv')
    metrics,parameters,curves=fit_all(train,test)
    metrics.to_csv(OUTPUT/'scores.csv',index=False)
    curves.to_csv(OUTPUT/'fitted_curves.csv',index=False)
    (OUTPUT/'parameters.json').write_text(json.dumps(parameters,indent=2)+'\n')
    render(curves,metrics)


if __name__=='__main__':
    main()
