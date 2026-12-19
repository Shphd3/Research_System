"""Train the SS3 bridge controls with the frozen compact training recipe."""
import argparse

import s3_route as r
from bridge_forms import BASE_ARM, DIRECT_SCALES, FORMS, build
from compact_run import compact_config


def config(item, cell, arm, bundle):
    cfg = compact_config(item, cell, BASE_ARM, bundle)
    cfg['mode'] = arm
    if arm in DIRECT_SCALES:
        cfg.update(intervention='learned unnormalized transition tables', scale=DIRECT_SCALES[arm])
    elif arm == 'embed_cuv_5':
        cfg['intervention'] = 'expected basis vector passed to each rewrite expert'
    else:
        cfg['intervention'] = 'reflect each conditioned write around its read key'
        cfg['train']['conditional_sgd']['derivative'] = (
            'Reflect the factored inverse-metric write around the per-example read key. '
            'Prediction reads the original key.'
        )
    return cfg


def init():
    r.init()
    r.st.build = build
    r.st.config = config
    r.st.coefficient = lambda mode: .01
    r.s.EXTRA_FILES.extend(r.SITE / name for name in ('bridge_forms.py', 's3_forms_run.py'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('data')
    parser.add_argument('--arms', nargs='+', choices=tuple(FORMS), required=True)
    parser.add_argument('--cells', nargs='+', default=r.st.CELLS)
    args = parser.parse_args()
    init()
    r.s.suite(args.name, args.data, args.arms, args.cells, lr=.003)
