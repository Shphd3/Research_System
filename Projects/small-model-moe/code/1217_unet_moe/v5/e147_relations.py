"""Generate matched relation worlds and controlled XOR trials with NumPy.

Every trial array has int64 columns (a, b, c, y, template, unit, edge, missing).
The truth rows give the person's team, the place's color swap, and the scene's
color reversal. Labels are the XOR of these three bits. Neutral rows have y=-1.
Only base and singles supply labeled history. Missing is analysis metadata and
must stay out of model inputs. For mismatch it describes the original unit.
Mismatch is a control for one donor update at a time.
"""

import numpy as np


COLUMNS = ('a', 'b', 'c', 'y', 'template', 'unit', 'edge', 'missing')


def _grid(*axes):
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, len(axes))


def _truth(seed, pairs, support):
    # Encode signed integer seeds without collisions or a global RNG dependency.
    entropy = 2 * seed if seed >= 0 else -2 * seed - 1
    support_seed, focal_seed = np.random.SeedSequence(entropy).spawn(2)
    familiar_rng = np.random.default_rng(support_seed)
    focal_rng = np.random.default_rng(focal_seed)
    truth = np.empty((3, support + 2 * pairs), dtype=np.int64)
    truth[:, :4] = (0, 0, 1, 1)
    pool = np.repeat(np.arange(2, dtype=np.int64), support // 2 - 2)
    for row in truth:
        row[4:support] = familiar_rng.permutation(pool)
    first = focal_rng.integers(0, 2, size=(3, pairs), dtype=np.int64)
    truth[:, support::2] = first
    truth[:, support + 1::2] = 1 - first
    return truth


def _trials(abc, truth, missing, *, template, unit=-1, edge=-1, labeled=True):
    result = np.empty((len(abc), len(COLUMNS)), dtype=np.int64)
    result[:, :3] = abc
    result[:, 3] = np.bitwise_xor.reduce(truth[np.arange(3), abc], axis=1) if labeled else -1
    result[:, 4] = template
    result[:, 5] = unit
    result[:, 6] = edge
    result[:, 7] = missing[result[:, 5]]
    return result


def _one_focus(focus, context):
    """Enumerate one focal role; order the other two roles by column index."""
    focus_context = _grid(focus, context, context)
    abc = np.empty((3, len(focus_context), 3), dtype=np.int64)
    for edge in range(3):
        order = [edge, *(role for role in range(3) if role != edge)]
        abc[edge][:, order] = focus_context
    return abc.reshape(-1, 3), np.repeat(np.arange(3), len(focus_context))


def build(seed: int, rotation: int, *, pairs: int = 6, support: int = 8) -> dict[str, np.ndarray]:
    """Return history, controls and probes for a fixed seed and history rotation.

    Pairs is a positive multiple of three. Support is a positive multiple of
    four. Each unit hides role (unit + rotation) % 3 from labeled history.
    Role bits and probe columns 0 through 6 are independent of rotation.
    Enumeration is by IDs and template indices, with no label-based ordering.
    """
    if pairs <= 0 or pairs % 3:
        raise ValueError('pairs must be a positive multiple of 3')
    if support <= 0 or support % 4:
        raise ValueError('support must be a positive multiple of 4')

    truth = _truth(seed, pairs, support)
    units = np.arange(pairs)
    missing = np.concatenate(((units + rotation % 3) % 3, [-1]))
    familiar = np.arange(support)
    focus = np.arange(support, support + 2 * pairs)
    both = np.arange(2)

    base = _grid(familiar, familiar, familiar, both)
    base = _trials(base[:, :3], truth, missing, template=base[:, 3])

    abc, edge = _one_focus(focus, familiar)
    abc = np.repeat(abc, 2, axis=0)
    edge = np.repeat(edge, 2)
    template = np.tile(both, len(abc) // 2)
    unit = (abc[np.arange(len(abc)), edge] - support) // 2
    hidden = edge == missing[unit]
    audit = _trials(abc, truth, missing, template=template, unit=unit, edge=edge)
    singles = audit[~hidden]
    neutral = _trials(abc[hidden], truth, missing, template=template[hidden],
                      unit=unit[hidden], edge=edge[hidden], labeled=False)

    donor_abc = np.repeat(focus[:, None], 3, axis=1)
    donor_unit = np.repeat(units, 2)
    donor = _trials(donor_abc, truth, missing, template=0, unit=donor_unit)
    retell = _trials(donor_abc, truth, missing, template=1, unit=donor_unit)

    bridge_abc, bridge_edge = _one_focus(focus, np.array([0, 2]))
    position = np.arange(len(bridge_abc))
    focal_id = bridge_abc[position, bridge_edge]
    bridge_unit = (focal_id - support) // 2
    bridge = _trials(bridge_abc, truth, missing, template=1, unit=bridge_unit, edge=bridge_edge)
    mismatch = bridge.copy()
    next_first = support + 2 * ((bridge_unit + 1) % pairs)
    offset = truth[bridge_edge, focal_id] ^ truth[bridge_edge, next_first]
    mismatch[position, bridge_edge] = next_first + offset

    offsets = _grid(both, both, both)
    novel_units = (units[:, None] + np.arange(3)) % pairs
    novel_abc = (support + 2 * novel_units[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    novel = _trials(novel_abc, truth, missing, template=1, unit=np.repeat(units, len(offsets)))

    old = _trials(_grid(*([np.arange(4)] * 3)), truth, missing, template=1)
    atomic_abc, atomic_edge = _one_focus(focus, np.array([0]))
    atomic_unit = (atomic_abc[np.arange(len(atomic_abc)), atomic_edge] - support) // 2
    atomic = _trials(atomic_abc, truth, missing, template=0, unit=atomic_unit, edge=atomic_edge)
    return dict(truth=truth, base=base, singles=singles, neutral=neutral, donor=donor,
                retell=retell, bridge=bridge, mismatch=mismatch, novel=novel, old=old,
                atomic=atomic, audit=audit)
