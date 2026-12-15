"""Histogram and exact quantiles of signed projections onto covariance directions."""

import numpy as np


def collect_signed(scores, labels, solutions, frequencies):
    histogram, statistics = [], []
    for (layer, site), values in scores.items():
        _, _, eigenvalues, trace, _ = solutions[layer,site]
        limit = 5 * np.sqrt(eigenvalues[0])
        edges = np.linspace(-limit, limit, 162)
        groups = [('All', values)]
        groups.extend((name, values[labels == i]) for i, name in enumerate(frequencies))
        for group, subset in groups:
            if not len(subset):
                continue
            quantiles = np.quantile(subset, [.01,.05,.25,.50,.75,.95,.99], axis=0)
            for j, x in enumerate(subset.T):
                counts, _ = np.histogram(x, edges)
                below, above = np.count_nonzero(x < edges[0]), np.count_nonzero(x > edges[-1])
                assert counts.sum() + below + above == len(x)
                for edge, (left, right, count) in enumerate(zip(edges[:-1], edges[1:], counts)):
                    histogram.append(dict(layer=layer,site=site,pc=j+1,frequency_bin=group,bin_id=edge,
                                          left=left,right=right,positions=len(x),count=count,
                                          share=count/len(x),density=count/(len(x)*(right-left))))
                stats = dict(layer=layer,site=site,pc=j+1,frequency_bin=group,positions=len(x),
                             eigenvalue=eigenvalues[j],fit_variance_share=eigenvalues[j]/trace,
                             mean=np.mean(x,dtype=np.float64),std=np.std(x,dtype=np.float64),
                             minimum=float(x.min()),maximum=float(x.max()),negative_fraction=np.mean(x<0),
                             below_display=int(below),above_display=int(above))
                stats.update({f'p{q:02d}':value for q,value in zip((1,5,25,50,75,95,99),quantiles[:,j])})
                statistics.append(stats)
    return histogram, statistics
