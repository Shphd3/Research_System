"""Learn a shared causal mixture of embedding similarities at four offsets."""
import math

import torch
from torch.nn import functional as F

from e1_model import _disable_autocast


def shifted_similarity(similarity, past, start, offset):
    length = similarity.shape[-1]
    if past:
        if offset > past:
            return torch.zeros_like(similarity[:, -1:])
        row = past - start - offset
        return F.pad(similarity[:, row:row + 1, :length - offset], (offset, 0))
    if offset >= length:
        return torch.zeros_like(similarity)
    return F.pad(similarity[:, :length - offset, :length - offset], (offset, 0, offset, 0))


def causal_probabilities(scores, future):
    scores = scores.masked_fill(future, -torch.inf)
    return F.pad(scores, (0, 1)).softmax(-1)[..., :-1].contiguous()


def precision_match(embeddings, past, rule, adjust):
    with _disable_autocast(embeddings.device):
        z = F.normalize(embeddings.float(), dim=-1)
        if rule == 'prec_stop':
            z = z.detach()
        start = max(0, past - 3)
        similarity = torch.bmm(z[:, start:], z.transpose(1, 2))
        s0, s1, s2, s3 = (shifted_similarity(similarity, past, start, r) for r in range(4))
        keys = torch.arange(z.shape[1], device=z.device)
        future = keys >= keys[past:, None]
        with torch.no_grad():
            coarse = causal_probabilities(16. * s0 - 11., future)
            relation = torch.stack((coarse.sum(-1), coarse.square().sum(-1),
                                    (coarse * s1).sum(-1), (coarse * s2).sum(-1)), dim=-1)
            query = z[:, past:]
            if rule in ('prec_query', 'prec_global'):
                relation = torch.zeros_like(relation)
            if rule in ('prec_relation', 'prec_global'):
                query = torch.zeros_like(query)
            features = torch.cat((query, relation), dim=-1) * math.sqrt(z.shape[-1])
        h0, h1, h2, h3 = adjust(features).tanh().split(1, dim=-1)
        scores = (16. + 6. * h0) * s0 + (4. + 6. * h1) * s1
        if rule != 'prec_short':
            scores = scores + 4. * h2 * s2 + 3. * h3 * s3
        p = causal_probabilities(scores - 11., future)
        return p, p.sum(-1), (p * s1).sum(-1)
