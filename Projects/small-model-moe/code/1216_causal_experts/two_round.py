"""Train S59 from sealed S58 checkpoints, using S59's own frozen release per world."""
import sys
from parent_release import ROOT,export,verify
from alias_matrix import matrix


def finish(world):
    if world not in range(121,137):
        raise ValueError(world)
    path=ROOT/f's58_nested{world}'
    verify(path)
    export('s58',0,world,'nested')
    matrix('s59',[str(world)],'eval')


if __name__=='__main__':
    for w in map(int,sys.argv[1:]):
        finish(w)

