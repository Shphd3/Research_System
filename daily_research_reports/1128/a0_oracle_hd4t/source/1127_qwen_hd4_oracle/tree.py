"""One shared bisection and target implementation, offline and online."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
import torch

SEED=20261112
def cooc(indices, values, width):
    # Separate presence counts from activation mass; zeroed TopK slots do not count.
    i=np.asarray(indices,dtype=np.int32)
    v=np.asarray(values,dtype=np.float32)
    X=sparse.csr_matrix(((v>0).astype(np.float32).ravel(),i.ravel(),
                         np.arange(0,i.size+1,i.shape[1],dtype=np.int64)),shape=(len(i),width))
    X.eliminate_zeros()
    mass=np.bincount(i.ravel(),weights=v.ravel(),minlength=width)
    W=(X.T@X).tocsr()
    return W,mass

def bisection(raw,mass,total,old=None,seed=SEED):
    W=sparse.csr_matrix(raw,dtype=np.float32,copy=True)
    n=W.diagonal().copy()
    a=np.flatnonzero(n>=20)
    if len(a)<16: raise ValueError(f'Only {len(a)} eligible atoms; need at least 16')
    W.setdiag(0)
    W.eliminate_zeros()
    r=sparse.diags((np.maximum(n,1)**-.5).astype(np.float32),format='csr')
    W=(r@W@r).tocsr()
    leaf=np.zeros(len(n),dtype=np.int64)
    splits=[]
    def split(group,level,prefix):
        if level==4:
            leaf[group]=prefix
            return
        local=W[group][:,group]
        node_seed=seed+(1<<level)-1+prefix
        d=np.asarray(local.sum(1)).ravel()
        scale=sparse.diags(np.maximum(d,1e-12)**-.5,format='csr')
        operator=scale@local@scale
        if operator.nnz and len(group)>2:
            start=np.random.default_rng(node_seed).normal(size=len(group)).astype(np.float32)
            _,vectors=eigsh(operator,k=2,which='LA',v0=start,tol=2e-4)
            axis=vectors[:,0]
            if axis[np.argmax(np.abs(axis))]<0: axis=-axis
            order=group[np.lexsort((group,axis))]
        else:
            order=np.sort(group)
        half=1<<(3-level)
        cum=np.cumsum(mass[order]); denom=cum[-1]
        kk=np.arange(half,len(order)-half+1)
        k=kk[np.argmin(np.abs(cum[kk-1]/max(denom,1e-20)-.5))]
        sides=order[:k],order[k:]
        relative=2*abs(2*cum[k-1]/max(denom,1e-20)-1)
        splits.append(dict(level=level+1,node=prefix,seed=node_seed,relative_mass_difference=float(relative)))
        for b,g in enumerate(sides):
            split(g,level+1,2*prefix+b)
    split(a,0,0)
    aligned=leaf.copy()
    if old is not None:
        # Sibling matching inside each matched parent keeps labels recursively coherent.
        def align(group,level,new_parent,old_parent):
            if level==4:
                aligned[group]=old_parent
                return
            right=(leaf[group]>>(3-level))&1
            old_code=old[group]>>(3-level)
            agree=sum(mass[group[(right==b)&(old_code==2*old_parent+b)]].sum() for b in (0,1))
            swap=sum(mass[group[(right==b)&(old_code==2*old_parent+1-b)]].sum() for b in (0,1))
            for b in (0,1):
                align(group[right==b],level+1,2*new_parent+b,2*old_parent+(b^int(swap>agree)))
        align(a,0,0,0)
        leaf=old.copy()
        budgets=np.full(4,.1*mass[a].sum())
        shifts=np.arange(3,-1,-1)
        branch=[np.bincount(leaf[a]>>shift,weights=mass[a],minlength=1<<(l+1))
                for l,shift in enumerate(shifts)]
        def violation(z,p):
            left,right=z[2*p:2*p+2]
            return 2*abs(left-right)/max(left+right,1e-20)
        # Apply moves only when each affected node remains balanced, or an
        # existing violation caused by EMA drift does not worsen. Keep the
        # budget as a hard constraint even when the two goals conflict.
        order=a[np.argsort(-mass[a],kind='stable')]
        def apply(ids):
            changes=[{} for _ in shifts]
            cost=np.zeros(4)
            for j in ids:
                start=int(leaf[j])>>shifts
                end=int(aligned[j])>>shifts
                for l in np.flatnonzero(start!=end):
                    x,y=int(start[l]),int(end[l])
                    cost[l]+=mass[j]
                    changes[l][x]=changes[l].get(x,0.)-mass[j]
                    changes[l][y]=changes[l].get(y,0.)+mass[j]
            if np.any(cost>budgets): return False
            undo=[]
            for z,delta in zip(branch,changes):
                parents={x//2 for x in delta}
                bound={p:max(.1,violation(z,p)) for p in parents}
                for i,v in delta.items():z[i]+=v
                undo.append((z,delta))
                if any(violation(z,p)>bound[p]+1e-10 for p in parents):
                    for z,d in undo:
                        for i,v in d.items():z[i]-=v
                    return False
            budgets[:]-=cost
            leaf[list(ids)]=aligned[list(ids)]
            return True
        for j in order:
            if leaf[j]!=aligned[j]:apply((j,))
        # Some leaf swaps can be mass balanced only as a pair; this also
        # handles trees with very few eligible atoms per leaf.
        candidates={}
        for j in order:
            x,y=leaf[j],aligned[j]
            if x!=y: candidates.setdefault((x,y),[]).append(j)
        for (x,y),left in candidates.items():
            if x>=y:continue
            right=candidates.get((y,x),[])
            for j in left:
                if leaf[j]==aligned[j]:continue
                avail=[k for k in right if leaf[k]!=aligned[k]]
                for k in sorted(avail,key=lambda k:(abs(mass[j]-mass[k]),int(k)))[:4]:
                    if apply((j,k)):break
        for j in order:
            if leaf[j]!=aligned[j]:apply((j,))
        actual=[float(mass[a[((leaf[a]>>s)!=(old[a]>>s))]].sum()/mass[a].sum()) for s in (3,2,1,0)]
    else: actual=None
    ratio=[]
    for level in range(4):
        z=np.bincount(leaf[a]>>(3-level),weights=mass[a],minlength=2**(level+1)).reshape(-1,2)
        ratio.append((2*np.abs(z[:,0]-z[:,1])/z.sum(1).clip(1e-20)).tolist())
    p=n[a]/max(total,1.)
    ww=np.log(1/np.clip(p,1e-20,1.))
    weight=np.zeros(len(n),dtype=np.float32)
    weight[a]=np.minimum(ww/max(np.median(ww),1e-12),3)
    return dict(leaf=torch.from_numpy(leaf),weight=torch.from_numpy(weight),eligible=len(a),
                splits=splits,movement=actual,final_imbalance=ratio,remaining_imbalance_due_to_cap=any(max(r)>.1000001 for r in ratio),proposed_aligned_leaf=torch.from_numpy(aligned))

@torch.no_grad()
def node_deltas(i, v, tree):
    """Return right-minus-left votes for all 15 internal nodes in heap order."""
    leaf = tree['leaf'][i.long()]
    val = v.float() * tree['weight'][i.long()]
    # Fixed slot order avoids atomic sums changing nearly tied routing.
    groups = torch.arange(16, device=i.device)
    score = torch.where(leaf[..., None] == groups, val[..., None], 0.).sum(dim=1)
    deltas = []
    for depth in range(1, 5):
        branches = score.reshape(len(i), 1 << depth, -1).sum(-1)
        deltas.append(branches[:, 1::2] - branches[:, 0::2])
    return torch.cat(deltas, dim=1)


@torch.no_grad()
def route_deltas(deltas, bias=None, *, return_delta=False):
    """Walk the tree, optionally returning the raw delta at each visited parent."""
    parent = torch.zeros(len(deltas), device=deltas.device, dtype=torch.long)
    path, visited = [], []
    for offset in (0, 1, 3, 7):
        node = offset + parent
        raw = deltas.gather(1, node[:, None]).squeeze(1)
        right = (raw if bias is None else raw + bias[node]) > 0
        parent = parent * 2 + right
        path.append(parent)
        if return_delta:
            visited.append(raw)
    path = torch.stack(path, dim=-1)
    return (path, torch.stack(visited, dim=-1)) if return_delta else path


@torch.no_grad()
def target_paths(i, v, tree, bias=None, *, return_delta=False):
    return route_deltas(node_deltas(i, v, tree), bias, return_delta=return_delta)
