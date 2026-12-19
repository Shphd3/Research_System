"""Counterfactual prefix panels. No two train rows have the same observable prefix."""
from panels import prepare, CODES, encode, BASE, HERE
import numpy as np
from stress_data import transformations

PSEEDS={'dev':range(621601,621605),'confirm':range(622001,622017)}
PANELS=('rewire','same','random_key')


def bits(code):
    return (((np.asarray(code)[:,None]>>np.arange(16))&1)*2-1).astype(np.int8)


def same_positions(rng):
    slots=rng.choice(8,4,replace=False)
    tables=[np.arange(256)]
    while len(tables)<5:
        perm=rng.permutation(slots)
        if (perm==slots).any():
            continue
        values=CODES.copy()
        values[:,slots]=CODES[:,perm]*rng.choice([-1,1],4)
        new=encode(values)
        if all((new!=t).mean()>=.75 for t in tables):
            tables.append(new)
    return np.stack(tables)


def make(seed,case):
    gen=np.random.default_rng(seed)
    # Code order here is strictly generation-side. Permute bits, signs, label codes and row order.
    perm=gen.permutation(16)
    signs=gen.choice([-1,1],16).astype(np.int8)
    normal=gen.permutation([i for i in range(65536) if (i&15)!=15])
    rare=gen.permutation(1024)
    # Reserve 16 nuisance strings and their bit-flipped twins for unseen tests.
    reps=gen.choice(512,16,replace=False)*2
    other=np.setdiff1d(rare,np.r_[reps,reps+1])
    train_code=np.concatenate([normal[:3840]]+[gen.choice(other,64,replace=False)*64+i*16+15 for i in range(4)])
    test_code=np.concatenate([normal[3840:4800]]+[reps*64+i*16+15 for i in range(4)])
    assert len(set(np.r_[train_code,test_code]))==len(train_code)+len(test_code)
    train_g=np.repeat(np.arange(5),[3840]+[64]*4)
    test_g=np.repeat(np.arange(5),[960]+[16]*4)
    base=gen.permutation(256)
    hold=gen.permutation(256)[:64]
    normal_items=gen.permutation(np.tile(np.arange(256),15))
    item=np.r_[normal_items,gen.choice(np.setdiff1d(np.arange(256),hold),256)]
    tr_order=gen.permutation(len(train_g))
    te_order=gen.permutation(len(test_g))
    table=transformations(gen,'rewire') if case!='same' else same_positions(gen)
    if case=='random_key':
        # Hold task, split and frequencies fixed. Only observed prefixes lose all label association.
        train_code=gen.permutation(train_code)
        test_code=gen.permutation(test_code)
    def present(code):
        return bits(code)[:,perm]*signs
    train=dict(h=present(train_code)[tr_order],j=item[tr_order,None],
               y=table[train_g,base[item]][tr_order,None])
    j=np.tile(hold,(len(test_g),1))
    test=dict(h=present(test_code)[te_order],j=j,y=table[test_g[:,None],base[j]][te_order],
              g=test_g[te_order],base=base,table=table,hold=hold,
              swap=present(test_code^16)[te_order],style=present(test_code^64)[te_order],
              switch_g=np.where(test_g>0,1+((test_g-1)^1),0)[te_order],
              perm=perm,signs=signs,train_g=train_g[tr_order])
    assert not np.intersect1d(hold,item[train_g>0]).size
    assert not set(map(bytes,train['h'])).intersection(map(bytes,test['h']))
    if case!='random_key':
        active=test['g']!=0
        for key in ['swap','style']:
            assert not set(map(bytes,train['h'])).intersection(map(bytes,test[key][active]))
        assert np.array_equal(test['swap'][active][:,perm!=4],test['h'][active][:,perm!=4])
    return dict(train=train,test=test)


if __name__=='__main__':
    prepare('prefix_inputs',PSEEDS,PANELS,make,[__file__,HERE/'panels.py',BASE/'stress_data.py'])

