"""Fit Common-induced signed margins on document-disjoint train/test splits."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from scipy.stats import norm, t

from cluster_config import RECORD, RUN

SOURCE = RUN/'attention'/'common_pair_margin_fit'
DESTINATION = RECORD/'common_pair_margin_fit'
SEED = 120902


def design(frame, center, scale, conditional):
    if not conditional:
        ones = np.ones((len(frame),1))
        return ones,ones
    variables = np.c_[frame.m0, np.log((frame['query']-frame.negative)/(frame['query']-frame.positive))]
    inputs = (variables-center)/scale
    heads = np.eye(8)[frame['head']]
    return np.column_stack((heads,inputs)),heads


def fit_t(delta, x, scale_x):
    dim = x.shape[1]
    scale_dim = scale_x.shape[1]

    def nll(p):
        location = x @ p[:dim]
        ds = scale_x @ p[dim:dim+scale_dim]
        scale = np.exp(ds)
        nu = np.exp(p[-1])
        z = (delta-location)/scale
        z2 = z**2
        log_terms = np.log1p(z2/nu)
        loss = (ds+.5*np.log(nu*np.pi)+gammaln(nu/2)-gammaln((nu+1)/2)
                +.5*(nu+1)*log_terms)
        denom = nu+z2
        dlocation = -(nu+1)*z/(scale*denom)
        dscale = 1-(nu+1)*z2/denom
        dnu = (.5/nu+.5*digamma(nu/2)-.5*digamma((nu+1)/2)
               +.5*log_terms-.5*(nu+1)*z2/(nu*denom)).mean()
        grad = np.r_[x.T @ dlocation/len(delta), scale_x.T @ dscale/len(delta),nu*dnu]
        return loss.mean(),grad

    params = np.r_[np.zeros(dim),np.full(scale_dim,np.log(np.std(delta))),np.log(6.)]
    result = minimize(nll,params,method='L-BFGS-B',jac=True,
                      bounds=[(None,None)]*dim+[(-6,6)]*scale_dim+[(np.log(1.1),np.log(200))],
                      options=dict(maxiter=600,ftol=1e-11))
    assert result.success, result.message
    return result.x[:dim],result.x[dim:-1],np.exp(result.x[-1])


def boot_rate(frame, eligible, event):
    counts=frame.assign(n=eligible.astype(int),positive=(eligible&event).astype(int)).groupby('doc')[['n','positive']].sum()
    matrix=counts.to_numpy()
    total=matrix.sum(axis=0)
    if not total[0]:
        return np.nan,np.nan,np.nan,0
    rng=np.random.default_rng(SEED)
    weights=rng.poisson(1,(800,len(matrix)))
    a,b=(weights @ matrix).T
    bounds=np.quantile(b[a>0]/a[a>0],[.025,.975])
    return total[1]/total[0],bounds[0],bounds[1],int(total[0])


def render(test, fitted):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42})
    delta = np.sort(test.delta.to_numpy())
    extent = np.quantile(delta,[.001,.999])
    grid = np.linspace(*extent,361)
    empirical = np.searchsorted(delta,grid,side='right')/len(delta)
    fig,ax = plt.subplots(figsize=(7.4,4.5),layout='constrained')
    title = 'How Common changes the evidence score margin'
    ax.set_title(title,fontsize=13,weight='semibold')
    ax.plot(grid,empirical,color='#20242b',lw=2.3,label='Held-out measurements')
    displayed = {'delta':grid,'heldout_cdf':empirical}
    for row in fitted:
        name,p = row['model'],row['parameters']
        if name=='normal':
            cdf=norm.cdf(grid,loc=p['mean'],scale=p['sd'])
            ax.plot(grid,cdf,color='#ad5523',ls=':',lw=1.7,label='Normal fit')
        elif name=='conditional_t':
            x,sx=design(test,np.array(p['center']),np.array(p['scale']),True)
            location=x @ p['location_coefficients']
            widths=np.exp(sx @ p['log_scale_coefficients'])
            cdf=np.array([t.cdf(value,p['df'],loc=location,scale=widths).mean() for value in grid])
            ax.plot(grid,cdf,color='#236091',ls='--',lw=1.8,label='Conditional Student t fit')
        else:
            cdf=t.cdf(grid,p['df'],loc=p['location_coefficients'][0],scale=np.exp(p['log_scale_coefficients'][0]))
        displayed[name+'_cdf']=cdf
    ax.axvline(0,color='#707784',lw=1,ls='--',alpha=.6)
    ax.set(xlabel='Change in evidence–competitor margin (attention logit units)',ylabel='Cumulative probability',
           xlim=extent,ylim=(0,1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.spines[['right','top']].set_visible(False)
    ax.grid(alpha=.22,color='#707784')
    ax.legend(frameon=False,fontsize=8.5,loc='lower right')
    fig.supxlabel(f'Qwen3.5-2B · L15 · {len(test):,} held-out query–head pairs · strongest no-Common competitor',
                  fontsize=8,color='#707784')
    target=DESTINATION/'common_margin_cdf'
    fig.savefig(target.with_suffix('.pdf'),metadata={'Title':title})
    fig.savefig(target.with_suffix('.png'),dpi=350,facecolor='white')
    plt.close(fig)
    pd.DataFrame(displayed).to_csv(target.with_suffix('.csv'),index=False)


def main():
    DESTINATION.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(SOURCE/'pairs.csv')
    np.testing.assert_allclose(raw.margin,raw.m0+raw.delta,atol=1e-8)
    np.testing.assert_allclose(raw.delta,raw.dcc+raw.dq_common+raw.dk_common,atol=1e-8)
    rng=np.random.default_rng(SEED)
    docs=rng.permutation(raw.doc.unique())
    holdout=docs[:len(docs)//5]
    raw['split']=np.where(raw.doc.isin(holdout),'heldout','fit')
    allocation=raw[['doc','split']].drop_duplicates().sort_values('doc')
    assert len(allocation)==len(docs)
    allocation.to_csv(DESTINATION/'document_split.csv',index=False)
    fitted,metrics,observed,parts=[],[],[],[]
    for policy, subset in raw.groupby('policy'):
        train=subset[subset.split=='fit']
        test=subset[subset.split=='heldout']
        delta=train.delta.to_numpy()
        center=np.array([train.m0.mean(),np.log((train['query']-train.negative)/(train['query']-train.positive)).mean()])
        scale=np.array([train.m0.std(),np.log((train['query']-train.negative)/(train['query']-train.positive)).std()])
        m0=test.m0.to_numpy()
        margin=test.margin.to_numpy()
        for event, keep, effect in (
            ('harmful_flip',m0>0,margin<0),('helpful_flip',m0<0,margin>0),
            ('delta_negative',np.ones(len(test),bool),test.delta.to_numpy()<0),
            ('delta_below_minus_log1000',np.ones(len(test),bool),test.delta.to_numpy() < -np.log(1000)),
        ):
            value,lo,hi,n=boot_rate(test,keep,effect)
            observed.append(dict(policy=policy,event=event,rate=value,lo=lo,hi=hi,eligible_pairs=n,
                                 total_pairs=len(test),documents=test.doc.nunique()))
        for name in ('delta','dcc','dq_common','dk_common'):
            v=test[name].to_numpy()
            q05,median,q95=np.quantile(v,[.05,.5,.95])
            parts.append(dict(policy=policy,term=name,mean=v.mean(),rms=np.sqrt((v**2).mean()),
                              p05=q05,median=median,p95=q95))
        for name in ('normal','student_t','conditional_t'):
            if name=='normal':
                location=np.full(len(test),delta.mean())
                widths=np.full(len(test),delta.std())
                distribution=norm
                args=()
                parameters=dict(mean=delta.mean(),sd=delta.std())
            else:
                conditional=name=='conditional_t'
                x,sx=design(train,center,scale,conditional)
                coeff,scoef,df=fit_t(delta,x,sx)
                x,sx=design(test,center,scale,conditional)
                location=x @ coeff
                widths=np.exp(sx @ scoef)
                distribution=t
                args=(df,)
                parameters=dict(location_coefficients=coeff.tolist(),log_scale_coefficients=scoef.tolist(),df=df,
                                center=center.tolist(),scale=scale.tolist())
            fitted.append(dict(policy=policy,model=name,parameters=parameters))
            nll=-distribution.logpdf(test.delta,*args,loc=location,scale=widths).mean()
            neg=distribution.cdf(-m0,*args,loc=location,scale=widths)
            pos=1-neg
            metrics.append(dict(policy=policy,model=name,nll=nll,
                flip_forecast=neg[m0>0].mean(),rescue_forecast=pos[m0<0].mean(),
                flip_brier=np.mean((neg[m0>0]-(margin[m0>0]<0))**2),
                rescue_brier=np.mean((pos[m0<0]-(margin[m0<0]>0))**2),
                total_pairs=len(test),test_documents=test.doc.nunique()))
    for file,values in [('heldout_metrics',metrics),('heldout_events',observed),('heldout_terms',parts)]:
        pd.DataFrame(values).to_csv(DESTINATION/f'{file}.csv',index=False)
    (DESTINATION/'parameters.json').write_text(json.dumps(fitted,indent=2)+'\n')
    (DESTINATION/'receipt.json').write_text((SOURCE/'receipt.json').read_text())
    render(raw[(raw.policy=='strong')&(raw.split=='heldout')],[row for row in fitted if row['policy']=='strong'])


if __name__=='__main__':
    main()
