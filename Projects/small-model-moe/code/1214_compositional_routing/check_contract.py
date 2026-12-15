"""Interface checks on dummy values. No optimization or use of formal inputs."""
import math
import torch

from routing import RosterScorer, encode, per_question_loss, top_two


def expect_invalid(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("accepted invalid input")


@torch.no_grad()
def check():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    rows = [["甲" if n % 2 else "乙", "丙", "丁", "戊"] for n in range(16)]
    a = {"question": "甲", "rows": rows}
    b = {"question": "乙丙丁戊", "rows": rows}
    expect_invalid(lambda: encode([dict(a, answers=[1])]))
    x = encode([a, b])
    ids = torch.tensor([[0, 2], [1, 3]])
    w = top_two(torch.tensor([[0., 1., 2., 3.], [4., 1., 3., 2.]]))
    assert w.tolist() == [[0, 0, .5, .5], [.5, 0, .5, 0]]
    bank = RosterScorer("dense").bank.state_dict()
    single_logits = []
    for arm in ("oracle", "random", "dense", "learned"):
        model = RosterScorer(arm).eval()
        model.bank.load_state_dict(bank)
        kw = {"oracle": ids} if arm == "oracle" else {"random_pair": ids} if arm == "random" else {}
        if arm != "oracle":
            expect_invalid(lambda: model(x, oracle=ids))
        if arm != "random":
            expect_invalid(lambda: model(x, random_pair=ids))
        s, w = model(x, **kw)
        assert s.shape == (2, 16) and torch.isfinite(s).all()
        assert (w.sum(1) == 1).all() and ((w > 0).sum(1) == (4 if arm == "dense" else 2)).all()
        if kw:
            assert torch.equal(torch.nonzero(w)[:, 1].view(2, 2), ids)
            expect_invalid(lambda: model(x, **{next(iter(kw)): torch.zeros_like(ids)}))
        shuffled, choices = model(encode([dict(q, rows=rows[::-1]) for q in [a, b]]), **kw)
        assert torch.allclose(shuffled.flip(1), s, atol=1e-6) and torch.equal(w, choices)
        alone, _ = model(encode([a]), **{k: v[:1] for k, v in kw.items()})
        assert torch.allclose(alone, s[:1], atol=1e-6)
        single, mask = model(x, single=ids[:, :1])
        assert torch.equal(mask.argmax(1), ids[:, 0])
        single_logits.append(single)
    assert all(torch.equal(a, single_logits[0]) for a in single_logits)
    good = torch.zeros(2, 16, dtype=torch.bool)
    good[0, :4] = good[1, :1] = True
    assert torch.allclose(per_question_loss(torch.zeros(2, 16), good), torch.full((2,), math.log(16)))
    print("PASS: four policies, single parity, input boundaries, row order, padding, CE")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    check()
