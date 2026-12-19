"""Candidate registry for the synthetic branch."""
def construct(mode):
    from ss_likelihood import Marginal, ARMS
    if mode in ARMS: return Marginal(mode)
    raise ValueError(mode)

