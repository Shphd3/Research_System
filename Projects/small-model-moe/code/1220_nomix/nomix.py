"""Build the two source files for the V7 A base no-fusion control."""

import argparse
from pathlib import Path


FUSION = b'                    fused = sum(sw[..., i:i+1] * value for i, value in enumerate(slots))'
LATEST = b'                    fused = v'
PAIR_ARMS = b"ARMS = ('base', 'unet2')"
PAIR_STRIDE = b"    cfg['stride'] = arch.config(arm)['stride']"


def replace_line(source, old, new):
    lines = source.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if line.rstrip(b'\r\n') == old]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one source line {old!r}, found {len(matches)}')
    index, = matches
    lines[index] = new + lines[index][len(old):]
    return b''.join(lines)


def build(v7_arch, pair_single, out):
    arch_source = replace_line(v7_arch.read_bytes(), FUSION, LATEST)
    entry = replace_line(pair_single.read_bytes(), PAIR_ARMS, b"ARMS = ('nomix',)")
    entry = replace_line(entry, PAIR_STRIDE, b"    cfg['stride'] = arch.config('base')['stride']")
    out.mkdir()
    for name, source in (('v7_arch.py', arch_source), ('pair_single.py', entry)):
        with (out / name).open('xb') as stream:
            stream.write(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7-arch', type=Path, required=True)
    parser.add_argument('--pair-single', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New source directory')
    args = parser.parse_args()
    build(args.v7_arch, args.pair_single, args.out)


if __name__ == '__main__':
    main()
