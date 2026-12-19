"""Cross-module properties independent of experiment scores and saved checkpoints."""
import numpy as np
import torch
from task import generate
from stress_data import CODES, encode, make_world
from stress import induction, DIRECT, observations
from study import shuffled, retrieval
from admission import sparse
from rotate import choose


def test_tail_split_is_on_sources_not_job_ids():
    for case in ('shared', 'partial', 'separate'):
        train, test = generate(13, case)
        for c in range(len(train['j'])):
            assert set(test['base'][train['j'][c]]).isdisjoint(test['base'][test['j'][c]])


def test_global_and_new_address_split():
    assert np.array_equal(encode(CODES), np.arange(256))
    for task in ('rewire', 'random', 'majority'):
        train, test, demo, query = make_world(112,task)
        assert set(train) == set(demo) == {'j','y'}
        hold = set(test['hold'])
        assert not hold.intersection(train['j'][test['g']>0].ravel())
        assert not hold.intersection(demo['j'].ravel())
        assert set(query['j'].ravel()) == hold
        first = observations(train, 3)
        train['y'][:, 3:] ^= 63
        later = observations(train, 3)
        assert all(np.array_equal(a,b) for a,b in zip(first[:3],later[:3]))


def test_two_observations_route_new_address():
    op = np.eye(8)
    op[0,0] = -1
    ops = np.stack([DIRECT,op,-np.eye(8)])
    support = dict(j=np.array([[0,5],[0,5],[0,5]]),y=np.array([[0,5],[1,4],[255,250]]))
    assert induction(ops, np.arange(256), support, 2).tolist() == [-1,0,1]


def test_sparse_superposition_and_fallback():
    y = CODES.copy()
    y[:,5] = np.sign(CODES[:,0]-CODES[:,6]+CODES[:,7])
    ops = sparse(CODES[None],y[None],np.array([0]))
    assert np.array_equal(ops[1,:,5], [1,0,0,0,0,0,-1,1])
    assert np.array_equal(encode(CODES @ ops[1]),encode(y))
    batch = CODES.reshape(64,4,8)
    no_changes = choose(ops, batch,batch)
    assert (no_changes==-1).all()


def test_shuffled_load_and_labels():
    original = np.array([-1,0,2,1,-1,0,1,2,2])
    perturbed = shuffled(original,42)
    assert (original != perturbed).any()
    assert np.array_equal(np.bincount(original+1),np.bincount(perturbed+1))
    assert np.array_equal(original==-1,perturbed==-1)


def test_retrieval_falls_back_without_residuals():
    assert (retrieval(np.zeros((256,16,16),int)).argmax(-1) == np.arange(16)).all()
