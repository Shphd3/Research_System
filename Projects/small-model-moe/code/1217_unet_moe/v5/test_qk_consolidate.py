from hashlib import sha256

import pytest
import torch

import qk_consolidate as c


@pytest.mark.parametrize('archive, first, last, other', [
    ('q58recent', 174201, 174360, 174401),
    ('q62recent', 174401, 174560, 174201),
])
def test_consolidate_archive_selects_its_world_range(archive, first, last, other):
    args = c.parse_args(['votes', '--archive', archive, '--worlds', str(first), str(last), '--workers', '4'])
    assert (args.archive, args.worlds, args.workers) == (archive, [first, last], 4)
    assert c.validate_worlds(args.archive, args.worlds) == tuple(range(first, last + 1))
    for worlds in ([first - 1], [last + 1], [first, other], [first, first]):
        with pytest.raises(AssertionError):
            c.validate_worlds(archive, worlds)


def test_consolidate_parser_rejects_other_archives():
    with pytest.raises(SystemExit):
        c.parse_args(['votes', '--archive', 'q54base', '--worlds', '174401'])


def test_q62_recent_training_cli_and_archive_binding():
    args = c.ar.parse_args(['q62recent', '--source', 'q62a', '--label', 'afree', '--worlds', '174401',
                            '--workers', '4', '--operation', 'train', '--arms', 'kblend',
                            '--init', 'identity', '--lr', '.08', '--write', 'guard', '--feedback', 'recent'])
    assert (args.name, args.label, args.worlds, args.workers, args.lr, args.feedback) == (
        'q62recent', 'afree', [174401], 4, .08, 'recent')
    c.ar.validate_feedback(args.operation, args.arms, args.init, args.write, args.feedback)
    assert c.ar.SOURCE_DATASETS[args.source] == 'v5h3'
    assert c.base.ARCHIVES[args.name] == ('q62a', 'v5h3')


def test_vote_thresholds_and_displacement_preserve_proposal_counts():
    votes = torch.tensor([[0, 3, 2, 0], [0, 2, 0, 0], [0, 3, 3, 0], [4, 0, 0, 0],
                          [0, 0, 0, 0], [0, 0, 1, 3]])
    old = torch.zeros(len(votes), dtype=torch.long)
    targets = c.vote_targets(votes, old)
    sentinel = c.r.CHANNELS
    assert targets.tolist() == [1, sentinel, sentinel, sentinel, sentinel, 3]
    moved = c.displace(targets, votes.sum(-1))
    assert moved.tolist() == [3, 1, sentinel, sentinel, sentinel, sentinel]
    torch.testing.assert_close(targets.bincount(), moved.bincount())


def test_vote_ledger_is_prefix_only_and_distinguishes_success():
    ledger = c.Votes()
    words = torch.zeros(5, 45, dtype=torch.long)
    words[:, 42] = 71
    words[:, 43] = torch.tensor([83, 83, 83, 83, 84])
    prior = torch.eye(4)[torch.tensor([1, 1, 1, 2, 3])]
    correct = torch.tensor([True, True, True, False, False])
    current = torch.zeros(c.r.PAIR_COUNT, dtype=torch.long)
    ledger.add(words[:2], prior[:2], correct[:2])
    before = c.vote_targets(ledger.success, current)
    assert before.eq(c.r.CHANNELS).all() and ledger.all.sum() == 2
    ledger.add(words[2:], prior[2:], correct[2:])
    assert ledger.all[:2].tolist() == [[0, 3, 1, 0], [0, 0, 0, 1]]
    assert ledger.success[:2].tolist() == [[0, 3, 0, 0], [0, 0, 0, 0]]
    assert c.vote_targets(ledger.success, current)[:2].tolist() == [1, c.r.CHANNELS]
    assert before.eq(c.r.CHANNELS).all()
    assert ledger.bytes == 2 * 144 * 4 * 8


def test_noop_edit_writes_exact_existing_head_and_preserves_adam():
    torch.manual_seed(27)
    core = c.base.st.core
    warm = core.Head(32, 32, dtype=torch.float32)
    fork, _ = c.ar.agg.fork(warm, 19, parts='k')
    model, adam = c.ar.new_arm(warm, fork, 19, 'kblend', init='identity')
    ledger = c.Votes()
    ledger.all[0, 0] = 2
    ledger.success[0, 0] = 2
    original = c.qr.weights_hash(model)
    moments = {name: value.clone() for name, value in adam.state_dict().items()}

    def digest(*arrays):
        return sha256(b''.join(value.tobytes() for value in arrays)).hexdigest()

    heads, audits = c.fit_edits(model, ledger, digest)
    for policy in c.POLICIES[1:]:
        assert audits[policy]['planned'] == audits[policy]['changed'] == 0
        c.install_head(model, heads[policy])
        assert c.qr.weights_hash(model) == original
        torch.testing.assert_close(adam.state_dict(), moments, atol=0, rtol=0)
