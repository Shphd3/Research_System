"""Mix-only candidate credit from the factual next-token distribution."""
import torch
from torch.nn import functional as F

import e89_credit


METHODS = ('policy_uncertain', 'policy_frequency', 'policy_flat')
FIELDS = ('ep_mass', 'ep_observed', 'ep_multiplier')
UNCERTAINTY_SCALE = 256
MASS_FLOOR = .05
COEFFICIENT = .05


def settings(cfg):
    method = cfg['mix_credit']
    weight = {
        'policy_uncertain': '1 / (1 + 256 * p_ij)',
        'policy_frequency': 'Indicator that j belongs to the sealed tail vocabulary (groups[2] tail_ids).',
        'policy_flat': '1',
    }[method]
    return dict(method=method, phase='mix', steps=cfg['mix'], coefficient=cfg['mix_extra'],
                precision='FP32', weight=weight,
                probability='p = stopgrad(softmax(factual logits)).',
                normalization='Z_i = sum_j p_ij*w_ij. M = stopgrad(max(mean_i Z_i, 0.05)).',
                objective='q_i = softmax(logits_i + log(w_i)) with stopped weights. '
                          'raw = sum_i w_i,y*(-log q_i,y)/(n*M) over n valid positions. '
                          'Zero-weight targets contribute zero. LM = native CE + 0.05*raw.',
                trace='credit_count counts valid targets with positive weight. ep_mass is mean_i Z_i '
                      'before the floor. ep_observed is mean_i w_i,y. ep_multiplier is '
                      '0.05*ep_observed/M. All three ep fields are zero in review.',
                accounting='One factual forward and one normal backward. Uncertain adds vocabulary-wide '
                           'FP32 weighting and a log-partition reduction. Frequency measures tail mass '
                           'from native log probabilities and computes conditional CE on tail targets. '
                           'Flat reuses native CE. Update timing and memory include objective work. '
                           'Review, evaluation and deployment use their native paths.')


def loss(logits, labels, rows, groups, method, coefficient, *, adjoint=None):
    """Return CE, LM, and device scalars in raw/count/trace order."""
    n = rows.numel()
    with torch.autocast(device_type=logits.device.type, enabled=False):
        scores = logits.flatten(0, 1)
        targets = labels.flatten()
        if n != targets.numel():
            scores, targets = scores[rows], targets[rows]
        scores = scores.float()
        count = scores.new_tensor(n)
        if method == 'policy_flat':
            ce = F.cross_entropy(scores, targets)
            one = scores.new_ones(())
            return ce, ce + coefficient * ce, (ce, count, one, one, one * coefficient)

        logp = scores.log_softmax(dim=-1)
        gold = logp.gather(-1, targets[:, None]).squeeze(-1)
        ce = -gold.mean()
        if method == 'policy_uncertain':
            logw = logp.detach().exp().mul_(UNCERTAINTY_SCALE).log1p_().neg_()
            gold_logw = logw.gather(-1, targets[:, None]).squeeze(-1)
            log_z = (logp + logw).logsumexp(dim=-1)
            mass = log_z.detach().exp().mean()
            gold_weight = gold_logw.exp()
            observed = gold_weight.mean()
            weighted_nll = (gold_weight * ((log_z - gold_logw) - gold)).mean()
        else:
            common, _, tail_ids = groups
            mass = logp.detach().index_select(-1, tail_ids).exp_().sum(-1).mean()
            tail_rows = (~common[targets]).nonzero(as_tuple=True)[0]
            count = scores.new_tensor(tail_rows.numel())
            observed = count / n
            if tail_rows.numel():
                tail_targets = torch.searchsorted(tail_ids, targets[tail_rows])
                tail_scores = scores[tail_rows[:, None], tail_ids]
                if adjoint is not None:
                    hidden, weight, path = adjoint
                    tail_scores = e89_credit.route(tail_scores, hidden, weight, rows[tail_rows],
                                                   tail_ids, logits.dtype, path)
                weighted_nll = F.cross_entropy(tail_scores, tail_targets, reduction='sum') / n
            else:
                weighted_nll = scores.new_zeros(())
        normalization = mass.clamp_min(MASS_FLOOR)
        raw = weighted_nll / normalization
        return ce, ce + coefficient * raw, (raw, count, mass, observed, coefficient * observed / normalization)
