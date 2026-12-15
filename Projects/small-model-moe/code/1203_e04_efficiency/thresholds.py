"""First observed 75% crossing and paired uncertainty with right censoring."""
from dataclasses import dataclass
import numpy as np

TARGET = .75
DATES = np.array([0, 20, 40, 80, 120, 160, 240, 320, 400, 600], dtype=int)

@dataclass(frozen=True)
class Crossing:
    observed: bool
    step: int
    cost: float
    previous_observation: float
    interpolated: float

def crossing(steps, dose, performance, admissible=None, target=TARGET):
    """Costs count seen examples or real tokens, including repeats; no curve smoothing."""
    steps = np.asarray(steps)
    dose = np.asarray(dose, dtype=float)
    value = np.asarray(performance, dtype=float)
    eligible = np.ones(value.shape, dtype=bool) if admissible is None else np.asarray(admissible, dtype=bool)
    if value.ndim != 1 or not (len(value) == len(dose) == len(steps) == len(eligible)):
        raise ValueError("Unaligned learning curve")
    if not np.all(np.isfinite(value)) or np.any((value < 0) | (value > 1)):
        raise ValueError("Invalid observed accuracy")
    if np.any(np.diff(steps) <= 0) or np.any(np.diff(dose) < 0):
        raise ValueError("Steps must increase and exposure cannot decrease")
    found = np.flatnonzero(eligible & (value >= target))
    if not len(found):
        return Crossing(False, int(steps[-1]), float(dose[-1]), float(dose[-1]), np.nan)
    j = int(found[0])
    prev = float(dose[max(0,j-1)])
    interpolated = np.nan
    if j and eligible[j-1] and value[j-1] < target and value[j] > value[j-1]:
        interpolated = prev + (dose[j]-prev)*(target-value[j-1])/(value[j]-value[j-1])
    return Crossing(True,int(steps[j]),float(dose[j]), prev, float(interpolated))

def ratio_bounds(control, proposed):
    """Data-cost ratio for measured points, or bounds from the last observation."""
    if control.observed and proposed.observed:
        if proposed.cost == 0:
            return (np.inf,np.inf) if control.cost > 0 else (0.,np.inf)
        v = control.cost / proposed.cost
        return v, v
    if not control.observed and proposed.observed:
        lower = np.inf if proposed.cost == 0 else control.cost/proposed.cost
        return lower, np.inf
    if control.observed and not proposed.observed:
        upper = np.inf if proposed.cost == 0 else control.cost/proposed.cost
        return 0., upper
    return 0.,np.inf

def quantile_bounds(low, high, alpha=.05):
    # Noninterpolated, outward percentile order statistics handle infinite endpoints.
    low = np.sort(np.asarray(low, float))
    high = np.sort(np.asarray(high, float))
    return (float(low[int(np.floor((len(low)-1)*alpha/2))]),
            float(high[int(np.ceil((len(high)-1)*(1-alpha/2)))]))

def bootstrap_indices(seeds=3,families=4,domains=9,n=1000,rng_seed=120304):
    rng=np.random.default_rng(rng_seed)
    return (rng.integers(seeds,size=(n,seeds)), rng.integers(families,size=(n,families)),
            rng.integers(domains,size=(n,domains)))

def entropy(counts):
    counts=np.asarray(counts,dtype=float)
    total=counts.sum(axis=-1,keepdims=True)
    if np.any(total<=0) or np.any(counts<0):raise ValueError('Invalid expert counts')
    prob=counts/total
    return -(prob*np.log2(np.where(prob>0,prob,1.))).sum(axis=-1)
