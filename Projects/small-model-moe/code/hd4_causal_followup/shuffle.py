"""Freeze an exact-count-stratified permutation of the original teacher leaf map."""
import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path

import numpy as np

EXP = Path("/data/250010109/MoE_Router/experiments")
ORIG = EXP/"1127_qwen_hd4_oracle"
OUT = EXP/"1130_hd4_causal_followup"
SEED = 20261130


def balanced_permutation(leaf, counts, strata, rng):
    """Shuffle within frequency groups, then conserve each leaf's event mass."""
    new = leaf.copy()
    blocks = [np.flatnonzero(strata==g) for g in np.unique(strata)]
    for ids in blocks:
        new[ids] = rng.permutation(leaf[ids])
    error = (np.bincount(new,weights=counts,minlength=16) -
             np.bincount(leaf,weights=counts,minlength=16)).astype(np.int64)
    nonzero = [ids for ids in blocks if len(ids)>1]
    for epoch in range(12):
        for ids in nonzero:
            indices = ids[rng.integers(len(ids),size=(max(4096,len(ids)*4),2))]
            for i,j in indices:
                a,b = new[i],new[j]
                d = counts[j]-counts[i]
                if a!=b and d*(error[a]-error[b]+d)<0:
                    new[i],new[j]=b,a
                    error[a]+=d
                    error[b]-=d
        if np.abs(error).sum()<100:
            break
    pools = defaultdict(set)
    for i,(g,c,k) in enumerate(zip(strata,counts,new)):
        pools[int(g),int(c),int(k)].add(i)
    sizes = sorted(set(zip(map(int,strata),map(int,counts))), reverse=True)
    for _ in range(4_000):
        if not error.any():
            return new
        source = int(np.argmax(error))
        choices = {}
        for g,c in sizes:
            for a in range(16):
                hi = pools.get((g,c,a))
                if not hi:
                    continue
                for b in range(16):
                    lo = pools.get((g,c-1,b))
                    if lo and a!=b and (a,b) not in choices:
                        choices[a,b] = (min(hi),min(lo))
            if len(choices)==240:
                break
        parents = {source:None}
        queue = deque([source])
        stop = None
        while queue and stop is None:
            a = queue.popleft()
            for b in range(16):
                if b in parents or (a,b) not in choices:
                    continue
                parents[b] = a
                if error[b]<0:
                    stop = b
                    break
                queue.append(b)
        if stop is None:
            break
        route = []
        n = stop
        while parents[n] is not None:
            route.append((parents[n],n))
            n = parents[n]
        for a,b in reversed(route):
            i,j = choices[a,b]
            g,c = int(strata[i]),int(counts[i])
            # Refind after the previous relay swap, which may have moved a feature.
            i = min(pools[g,c,a])
            j = min(pools[g,c-1,b])
            pools[g,c,a].remove(i)
            pools[g,c-1,b].remove(j)
            pools[g,c,b].add(i)
            pools[g,c-1,a].add(j)
            new[i],new[j]=b,a
            error[a]-=1
            error[b]+=1
    raise ValueError(f"Cannot match exact build marginals: {error.tolist()}")


def calibration(before, after, idf):
    """Audit actual deterministic route changes on independent frozen Qwen text."""
    asset = EXP/"1126_sae_feature_clusters/qwen_test.npz"
    with np.load(asset) as f:
        idx = f["j"].reshape(-1,50)
        v = f["v"].reshape(-1,50).astype(np.float32)
    values = v.clip(min=0)*idf[idx]
    rows = np.arange(len(idx))[:,None]
    def route(leaf):
        scores = np.zeros((len(idx),16),dtype=np.float32)
        np.add.at(scores,(rows,leaf[idx]),values)
        parent = np.zeros(len(idx),dtype=np.int32)
        result = []
        for width in (2,4,8,16):
            sums = scores.reshape(len(idx),width,-1).sum(-1)
            parent = 2*parent+(sums[rows[:,0],2*parent+1]>sums[rows[:,0],2*parent])
            result.append(parent.copy())
        return result
    a,b = route(before),route(after)
    result = []
    for k,x,y in zip((2,4,8,16),a,b):
        t0 = np.bincount(x,minlength=k)/len(x)
        t1 = np.bincount(y,minlength=k)/len(y)
        result.append(dict(depth_experts=k,path_fraction_changed=float(np.mean(x!=y)),
            actual_load_total_variation=float(.5*np.abs(t0-t1).sum())))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    build = EXP/"1126_sae_feature_clusters/tree16000/top50.npy"
    reference = ORIG/"teacher_map.npz"
    with np.load(reference) as f:
        leaf, weight = f["leaf"], f["weight"]
    counts = np.bincount(np.load(build, mmap_mode="r").ravel(), minlength=len(leaf))
    rng = np.random.default_rng(SEED)
    strata = np.floor(np.log1p(counts)/np.log(1.25)).astype(np.int32)
    new = balanced_permutation(leaf,counts,strata,rng)
    for group in np.unique(strata):
        mask = strata==group
        np.testing.assert_array_equal(np.bincount(new[mask],minlength=16),
                                      np.bincount(leaf[mask],minlength=16))
    old_mass = np.bincount(leaf, weights=counts,minlength=16)
    new_mass = np.bincount(new, weights=counts,minlength=16)
    np.testing.assert_array_equal(old_mass,new_mass)
    changed = new != leaf
    audit = dict(seed=SEED, exact_build_event_counts_by_leaf=old_mass.astype(int).tolist(),
                 features_moved=int(changed.sum()), features=len(leaf),
                 build_event_mass_moved=float(counts[changed].sum()/counts.sum()),
                 active_mass_moved_by_depth=[
                     float(counts[(new>>bits)!=(leaf>>bits)].sum()/counts.sum()) for bits in (3,2,1,0)],
                 criterion="log-frequency strata (1.25x); exact total construction event mass per leaf; frozen IDF and load-bias code")
    audit["frozen_calibration"] = calibration(leaf,new,weight)
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/"teacher_map_shuffled.npz"
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f,leaf=new,weight=weight)
    path.with_suffix(".tmp").replace(path)
    audit["original_map_sha256"] = hashlib.sha256(reference.read_bytes()).hexdigest()
    audit["shuffled_map_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.out/"shuffle_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
