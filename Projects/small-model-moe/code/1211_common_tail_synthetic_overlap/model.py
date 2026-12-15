"""Two-position v1 Attention on its active coordinates, with explicit parameter overlap."""

from dataclasses import dataclass

import numpy as np
import torch

from reference import Condition, zipf


DTYPE = torch.float64
SIGN_PAIRS = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=DTYPE)
Q, K, V = slice(0, 2), slice(2, 4), 4


def two_position_weight(margin: torch.Tensor) -> torch.Tensor:
    scores = torch.stack((margin, torch.zeros_like(margin)), dim=-1)
    return torch.softmax(scores, dim=-1)[..., 0]


def attention_value(weight, value_plus, value_minus):
    # The two weights sum to one. This form preserves identical values bitwise.
    return value_minus + weight * (value_plus - value_minus)


def tail_forward(margin, gain, z, z_prime):
    return gain * attention_value(two_position_weight(margin), z, z_prime)


@dataclass(frozen=True)
class Examples:
    """Sparse input: common and fact coefficients plus evidence/distractor role IDs."""

    i: torch.Tensor
    j: torch.Tensor
    k: torch.Tensor
    c: torch.Tensor
    z: torch.Tensor
    z_prime: torch.Tensor

    def histogram(self, clusters: int) -> torch.Tensor:
        signs = 2 * (self.z < 0).long() + (self.z_prime < 0).long()
        return torch.bincount(4 * self.i + signs, minlength=4 * clusters).view(clusters, 4)


def explicit_examples(config: dict, rng: np.random.Generator, n: int) -> Examples:
    signs = torch.as_tensor(2 * rng.integers(0, 2, size=(3, n)) - 1, dtype=DTYPE)
    return Examples(
        torch.from_numpy(rng.choice(config["tail_clusters"], p=zipf(config), size=n)),
        torch.from_numpy(rng.integers(config["directions_per_cluster"], size=n)),
        torch.from_numpy(rng.integers(config["common_directions"], size=n)),
        *signs,
    )


class Attention:
    def __init__(self, config: dict, conditions: list[Condition]):
        self.temp = config["temperature"]
        self.gamma = config["gamma"]
        self.num_common = config["common_directions"]
        self.num_clusters = config["tail_clusters"]
        self.group_size = config["clusters_per_expert"]
        self.num_experts = self.num_clusters // self.group_size
        self.is_mixture = torch.tensor([c.model == "M1" for c in conditions])[:, None]
        self.A = torch.tensor([c.A for c in conditions], dtype=DTYPE)[:, None]
        self.kappa = torch.tensor([c.kappa for c in conditions], dtype=DTYPE)[:, None, None]
        self.common_share = self.kappa.sqrt()
        self.tail_share = (1.0 - self.kappa).sqrt()

        p = torch.from_numpy(zipf(config))
        self.p = p
        expert_p = p.view(self.num_experts, self.group_size)
        probs_conditional = expert_p / expert_p.sum(dim=1, keepdim=True)
        self.pi = torch.where(self.is_mixture, probs_conditional.flatten(), p)
        expert_max = probs_conditional.max(dim=1).values.repeat_interleave(self.group_size)
        pi_max = torch.where(self.is_mixture, expert_max, p.max())
        self.eta_qk = self.gamma * self.temp / (config["g0"] * pi_max)
        self.eta_v = self.gamma / pi_max

        # With w=(1,0), h=(0,1), v=1, the reference starts at U=Z=v=1.
        b0 = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0], dtype=DTYPE)
        self.b0 = b0.expand(len(conditions), self.num_clusters, -1).clone()
        self.theta_c_initial = self.common_share * self.b0
        self.theta_c = self.theta_c_initial.clone()
        self.theta_r = self.tail_share * self.b0

    def effective(self, theta_c=None, theta_r=None):
        if theta_c is None:
            theta_c = self.theta_c
        if theta_r is None:
            theta_r = self.theta_r
        shared = self.common_share * theta_c + self.tail_share * theta_r
        return torch.where(self.is_mixture[..., None], theta_r, shared)

    def common_gains(self, theta_c=None):
        if theta_c is None:
            theta_c = self.theta_c
        # The shared coordinates influence distinct protected outputs, including
        # those tied to the effective tail Q and K. The Common values are equal
        # at the two positions, so the shared Softmax does not change this gain.
        change = (theta_c - self.theta_c_initial).flatten(1)
        fixed = change.new_zeros((len(change), self.num_common - change.shape[1]))
        return 1.0 + torch.cat((change, fixed), dim=1)

    def scores(self, b: torch.Tensor) -> torch.Tensor:
        # Query is the role readout w; the evidence key is h and the
        # distractor's tail key is zero. Their fixed Common gap is -A.
        return (b[..., Q] * b[..., K]).sum(dim=-1) / self.temp - self.A

    def sign_losses(self, margin, b):
        out = tail_forward(margin[..., None], b[..., V, None], SIGN_PAIRS[:, 0], SIGN_PAIRS[:, 1])
        return 0.5 * (out - SIGN_PAIRS[:, 0]).square()

    def example_losses(self, examples: Examples, b, theta_c=None):
        # In the orthogonal output basis, each sample has the two nonzero
        # coordinates e_k and t_{i,j}. The fact/role indices are kept sparse.
        margin = self.scores(b)[:, examples.i]
        fact_gain = b[:, examples.i, V]
        tail = tail_forward(margin, fact_gain, examples.z, examples.z_prime)
        common_score = torch.where(self.is_mixture, 0.0, margin)
        common_value = examples.c * self.common_gains(theta_c)[:, examples.k]
        common = attention_value(two_position_weight(common_score), common_value, common_value)
        return 0.5 * (tail - examples.z).square(), 0.5 * (common - examples.c).square()

    def counts_to_weights(self, counts):
        cluster_counts = counts.sum(dim=-1)
        global_counts = cluster_counts.sum(dim=-1, keepdim=True)
        expert_counts = cluster_counts.view(-1, self.num_experts, self.group_size).sum(dim=-1)
        denom = torch.where(
            self.is_mixture, expert_counts.repeat_interleave(self.group_size, dim=1), global_counts
        )
        # Zero divided by one gives exactly zero loss for an empty expert.
        return counts.to(DTYPE) / denom.clamp_min(1)[..., None], expert_counts

    def cap(self, margin_grad):
        nominal = -self.eta_qk * margin_grad / self.temp
        expert_max = nominal.abs().view(-1, self.num_experts, self.group_size).amax(dim=-1)
        block_max = torch.where(self.is_mixture, expert_max, expert_max.amax(dim=-1, keepdim=True))
        scale = self.gamma / block_max.clamp_min(self.gamma)
        cluster_scale = scale.repeat_interleave(self.group_size, dim=1)
        return cluster_scale, nominal, scale

    def step(self, weights, active, counts=None):
        theta = self.theta_r.detach().requires_grad_()
        before = self.effective(theta_r=theta)
        margin = self.scores(before)
        sample_losses = self.sign_losses(margin, before)
        objectives = (sample_losses * weights).sum(dim=(-2, -1))
        grad_r, grad_margin = torch.autograd.grad(objectives.sum(), (theta, margin))
        with torch.no_grad():
            clip, nominal, block_clip = self.cap(grad_margin)
            rate_qk = (self.eta_qk * clip)[..., None].expand(-1, -1, 4)
            lr = torch.cat((rate_qk, self.eta_v[..., None]), dim=-1)
            # Freeze theta_c and take SGD only on theta_r. The effective map
            # and its Jacobian already account for all attenuation.
            self.theta_r = theta - lr * grad_r * active[:, None, None]
            after = self.effective()
            delta_b = after - before
            delta_theta_r = self.theta_r - theta
            risks = self.sign_losses(self.scores(after), after).mean(dim=-1)
            if counts is None:
                sample_mean = sample_losses.mean(dim=-1) @ self.p
            else:
                sample_mean = (sample_losses * counts).sum(dim=(-1, -2)) / counts.sum(dim=(-1, -2))
            return risks, objectives.detach(), sample_mean, block_clip, nominal, delta_b, delta_theta_r

    @property
    def initial_error(self) -> float:
        return float((self.effective() - self.b0).abs().max())
