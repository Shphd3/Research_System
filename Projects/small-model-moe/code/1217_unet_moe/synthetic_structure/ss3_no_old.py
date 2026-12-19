"""Can SS3 demonstrations identify the missing final answer without old rows?

Standalone CPU diagnostic. solve() consumes a 16x16 array of *visible* novel
answers alone, indexed by arbitrary opaque names. It never receives old tables,
world IDs, parent labels, group labels, target identity or any test answer.
Local supports overapproximate the answer set. A lower support needs a fully
verified set of four input permutations and four change tables. The two bound
what is identifiable when capped.
"""
import argparse
from functools import lru_cache
from itertools import combinations,permutations,product
import shutil
import time

import numpy as np
from ss3_tasks import HERE,ROOT,read,save,seal,sha,verify,strict,check_files

GROUPS = np.asarray(list(combinations(range(16),4)),dtype=np.int16)
ORDER = tuple(permutations(range(4)))
ALIGN = np.asarray([((0,1,2,3),*tail) for tail in product(ORDER,repeat=3)],dtype=np.int16)
QUADS = np.indices((16,)*4,dtype=np.int16).reshape(4,-1).T
PAIRS = tuple(combinations(range(4),2))


class Limit(Exception):
    """Completeness must be downgraded whenever the CPU budget expires."""


class Budget:
    def __init__(self,seconds=30,nodes=1_000_000,partitions=128):
        self.deadline = time.monotonic()+seconds
        self.maximum = nodes
        self.partitions = partitions
        self.nodes = 0

    def take(self):
        self.nodes+=1
        if self.nodes>self.maximum:raise Limit('node limit')
        if time.monotonic()>=self.deadline:raise Limit('time limit')


def function_partitions(observed):
    # For one function, an output colour of multiplicity m appears up to
    # m times per observed row and at least 2m times across four rows, since
    # each latent input is demonstrated by at least two aliases.
    counts = (observed[:,:,None]==np.arange(16)).sum(1)
    group = counts[GROUPS]
    lo,hi = group.max(1),group.sum(1)//2
    compatible = (lo.sum(1)<=16)&(hi.sum(1)>=16)&(lo<=hi).all(1)
    buckets = [[] for _ in range(16)]
    for q in GROUPS[compatible]:
        mask = sum(1<<int(i) for i in q)
        buckets[q[0]].append((q,mask))

    def expand(rest,chosen):
        if not rest:
            yield np.array(chosen)
            return
        first = (rest&-rest).bit_length()-1
        for q,mask in buckets[first]:
            if mask&rest==mask:
                yield from expand(rest^mask,chosen+[q])
    yield from expand(65535,[])


def pair_tables(observed):
    a,b = observed[:,None,:,None],observed[None,:,None,:]
    return (a<0)|(b<0)|(a==b)


def parents(groups,pair):
    # Parent numbers can be chosen arbitrarily for the first function.
    # For every pair of parents each x on one side must have at least one
    # compatible x on the other. No global bijection is assumed *yet*.
    indexes = groups[np.arange(4)[None,:,None],ALIGN]
    for p,q in PAIRS:
        if not len(indexes):break
        a = pair[indexes[:,0,p],indexes[:,0,q]]
        for g in (1,2,3):
            a &= pair[indexes[:,g,p],indexes[:,g,q]]
        keep = a.any(1).all(1)&a.any(2).all(1)
        indexes = indexes[keep]
    return indexes


def local_quads(obs,table,rows):
    choices = QUADS
    for p,q in PAIRS:
        possible = table[rows[:,p],rows[:,q]].all(0)
        choices = choices[possible[choices[:,p],choices[:,q]]]
        if len(choices)<16:return None
    # Each tuple contains one input per parent that *could* give the same
    # intermediate. The function's output must be observed by >=2 parents.
    votes = np.stack([obs[rows[:,p]].T[choices[:,p]] for p in range(4)],1)
    enough = ((votes>=0).sum(1)>=2).all(1)
    choices,votes = choices[enough],votes[enough]
    if any(np.unique(col).size!=16 for col in choices.T):return None
    return choices,votes.max(1)


def add_candidates(support,rows,edges,output):
    for p in range(4):
        support[rows[:,p,None],edges[:,p],output.T] = True


def latent_names(outputs,budget):
    """Find one simultaneous intermediate naming with six fixed points per rule.

    Different valid namings of the same 16 matched tuples have identical
    *final* answers. Searching for a single such naming is sufficient.
    """
    hit = outputs[:,None,:]==np.arange(16)[None,:,None]
    count = hit.sum(2)
    rank = np.argsort(-count.max(1))
    count = count[rank]
    upper = np.r_[np.cumsum(count.max(1)[::-1])[::-1],0].tolist()
    if upper[0]<24:return None
    possible = [[0]*4 for _ in range(17)]
    options = []
    for i in reversed(range(16)):
        possible[i] = [possible[i+1][g]|1<<int(outputs[rank[i],g]) for g in range(4)]
    for i in range(16):
        options.append([(int(z),tuple(int(k) for k in hit[rank[i],z]))
                        for z in np.argsort(-count[i])])

    @lru_cache(maxsize=32768)
    def assign(i,available,need):
        budget.take()
        if sum(need)>upper[i]:return None
        if i==16:return ()
        if any((a&available).bit_count()<k for a,k in zip(possible[i],need)):return None
        for z,ticks in options[i]:
            bit = 1<<z
            if not bit&available:continue
            remain = tuple(a-b for a,b in zip(need,ticks))
            if min(remain)<0:continue
            suffix = assign(i+1,available^bit,remain)
            if suffix is not None:return (z,*suffix)
        return None
    values = assign(0,65535,(6,)*4)
    if values is None:return None
    return np.asarray(values)[np.argsort(rank)]


def verify_tables(obs,rows,P,R):
    """Check a complete solution and return its final table in opaque order."""
    assert np.array_equal(np.sort(rows.ravel()),np.arange(16))
    assert (np.sort(P,axis=1)==np.arange(16)).all()
    assert ((R==np.arange(16)).sum(1)==6).all()
    assert R.min()>=0 and R.max()<16
    predicted = np.empty((16,16),int)
    inverse = np.argsort(P,axis=1)
    for g in range(4):
        predicted[rows[g]] = R[g,P]
        seen = np.take_along_axis(obs[rows[g]],inverse,axis=1)>=0
        assert (seen.sum(0)>=2).all()
    assert np.array_equal(predicted[obs>=0],obs[obs>=0])
    return predicted


def exact_solutions(obs,rows,edges,outputs,budget):
    # One obligation for every (parent,input) pair. Each selected quartet
    # covers four obligations, and no obligation may be covered twice.
    positions = edges+16*np.arange(4)
    bins = [0]*64
    covered = []
    for i,quad in enumerate(positions.tolist()):
        covered.append(sum(1<<p for p in quad))
        for p in quad:bins[p]|=1<<i
    collisions = [bins[a]|bins[b]|bins[c]|bins[d] for a,b,c,d in positions.tolist()]

    def visit(rest,active,chosen):
        budget.take()
        if rest:
            scan,best = rest,len(edges)+1
            while scan:
                bit = scan&-scan
                now = active&bins[bit.bit_length()-1]
                size = now.bit_count()
                if not size:return
                if size<best:best,candidates=size,now
                if size==1:break
                scan^=bit
            while candidates:
                take = candidates&-candidates
                i = take.bit_length()-1
                yield from visit(rest^covered[i],active&~collisions[i],chosen+[i])
                candidates^=take
            return
        assert len(chosen)==16
        labels = latent_names(outputs[chosen],budget)
        if labels is None:return
        P = labels[np.argsort(edges[chosen].T,axis=1)]
        R = outputs[chosen][np.argsort(labels)].T
        answer = verify_tables(obs,rows,P,R)
        yield answer,(rows.copy(),P.copy(),R.copy())
    yield from visit((1<<64)-1,(1<<len(edges))-1,[])


def solve(visible,**limits):
    obs = np.asarray(visible,dtype=np.int16)
    assert obs.shape==(16,16) and ((obs>=0).sum(1)==12).all()
    assert obs.min()==-1 and obs.max()<16
    budget = Budget(**limits)
    local,lower = [np.zeros((16,16,16),bool) for _ in range(2)]
    table = pair_tables(obs)
    pending,witness = [],[]
    stats = dict(partitions=0,alignments=0,viable=0,witnessed_covers=0,limit=None)
    phase = 'local'
    try:
        for group in function_partitions(obs):
            budget.take()
            if stats['partitions']>=budget.partitions:raise Limit('partition limit')
            stats['partitions']+=1
            matched = parents(group,table)
            stats['alignments']+=len(matched)
            for rows in matched:
                budget.take()
                q = local_quads(obs,table,rows)
                if q is None:continue
                stats['viable']+=1
                add_candidates(local,rows,*q)
                # Store just 16 row IDs until full-cover search. This bounds
                # memory even if an unusually weak instance survives.
                pending.append(rows.copy())
        phase = 'full'
        for rows in pending:
            budget.take()
            q = local_quads(obs,table,rows)
            for y,proof in exact_solutions(obs,rows,*q,budget):
                stats['witnessed_covers']+=1
                i,j = np.indices((16,16))
                if not lower[i,j,y].all():
                    witness.append(proof)
                    lower[i,j,y] = True
                if np.array_equal(lower,local):break
            if np.array_equal(lower,local):break
        phase = 'resolved'
    except Limit as exc:
        stats['limit'] = str(exc)
        if phase=='local':
            # Unvisited partitions may support any colour.
            local[obs<0] = True
            i,j = np.where(obs>=0)
            local[i,j,obs[i,j]] = True
    upper = lower.copy() if phase=='resolved' else local.copy()
    assert (lower<=upper).all() and (upper<=local).all()
    # Every input comes from an independently checked positive generator.
    # A purported exact search with no support contradicts the contract.
    assert upper.any(2).all()
    stats.update(nodes=budget.nodes,witnesses=len(witness),phase=phase)
    return dict(local=local,lower=lower,upper=upper,
                groups=np.asarray([t[0] for t in witness],dtype=np.int16).reshape(-1,4,4),
                first=np.asarray([t[1] for t in witness],dtype=np.int16).reshape(-1,4,16),
                changes=np.asarray([t[2] for t in witness],dtype=np.int16).reshape(-1,4,16)),stats


def score(values,opaque,obs,support):
    # This stage is called ONLY after solving has finished. Raw row ordering,
    # target identity and hidden answers are used strictly for scoring.
    idx = np.argsort(values['names'])[opaque]-4
    assert np.array_equal(np.sort(idx),np.arange(16))
    true = values['c1n0'][4:][idx]
    assert np.array_equal(obs,np.where(values['allowed'][idx],true,-1))
    i,j = np.indices(obs.shape)
    assert support['upper'][i,j,true].all()
    local,lower,upper = (support[k] for k in ('local','lower','upper'))
    resolved = upper.sum(2)==1
    predicted = upper.argmax(2)
    conflict = lower.sum(2)>1
    doubtful = ~(resolved|conflict)
    holes = obs<0
    target = holes&values['target'][idx,None]
    changed = target&values['role_c1n0'][4:][idx].astype(bool)
    result = {}
    for field,mask in {'all':holes,'target':target,'change':changed}.items():
        counts = dict(n=int(mask.sum()),local_unique=int((mask&(local.sum(2)==1)).sum()),
                      unique=int((mask&resolved).sum()),conflict=int((mask&conflict).sum()),
                      wrong=int((mask&resolved&(predicted!=true)).sum()),
                      unknown=int((mask&doubtful).sum()))
        assert counts['unique']+counts['conflict']+counts['unknown']==counts['n']
        result.update({field+'_'+k:v for k,v in counts.items()})
    return result


def inspect(source,name):
    assert source in ('ss_d3','ss_v3') and name.isidentifier()
    dest = ROOT/'analysis'/name
    dest.mkdir(parents=True)
    strict(['um1217_inputs_'+source],dest/'access.json')
    inputs = verify('inputs/'+source)
    cert = ROOT/'certificates'/source
    cm = read(cert/'manifest.json')
    check_files(cert,cm['files'])
    assert cm['dataset']==sha(ROOT/'inputs'/source/'manifest.json')
    records = []
    for record in inputs['records']:
        w = record['w']
        with np.load(cert/f'w{w}_c1n0.npz') as raw:
            obs = raw['visible'][4:].copy()
            opaque = raw['opaque'][4:].copy()
        start = time.monotonic()
        evidence,stats = solve(obs)
        stats['seconds'] = time.monotonic()-start
        # Consistency of witness files is independent of the generated table.
        reconstructed = np.zeros_like(evidence['lower'])
        i,j = np.indices(obs.shape)
        for rows,P,R in zip(evidence['groups'],evidence['first'],evidence['changes'],strict=True):
            out = verify_tables(obs,rows,P,R)
            reconstructed[i,j,out] = True
        assert np.array_equal(evidence['lower'],reconstructed)
        with np.load(ROOT/'inputs'/source/f'w{w}.npz') as values:
            measures = score(values,opaque,obs,evidence)
        row = dict(w=w,family=record['family'],**stats,**measures)
        records.append(row)
        np.savez_compressed(dest/f'w{w}.npz',visible=obs,opaque=opaque,**evidence)
        print(w,row['phase'],row['partitions'],row['viable'],row['nodes'],
              row['all_local_unique'],row['all_unique'],row['all_conflict'],row['all_unknown'],
              round(row['seconds'],3),flush=True)
    save(dest/'report.json',records)
    shutil.copyfile(HERE/'ss3_no_old.py',dest/'ss3_no_old.py')
    seal(dest,dict(source=source,certificate=sha(cert/'manifest.json'),dataset=cm['dataset'],
                   diagnostic='new demonstrations only conditional on the C+ grammar, no old rows',
                   local='row-compatible input quartets; an outer bound on possible final answers',
                   upper='possible final answers, exact if phase=resolved; local if capped',
                   lower='witnessed final answers from valid input permutations and change tables',
                   positive='upper singleton under known data-generating assumptions',
                   conflict='at least two different final answers verified by complete witnesses',
                   limits='per world: 30 seconds, one million nodes and 128 function partitions'))
    check_files(dest,read(dest/'manifest.json')['files'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('source',choices=['ss_d3','ss_v3'])
    cli.add_argument('name')
    args = cli.parse_args()
    inspect(args.source,args.name)

