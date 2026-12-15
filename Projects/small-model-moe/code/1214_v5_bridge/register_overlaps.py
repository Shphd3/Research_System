"""Frozen CPU treatment grid and independent window audit."""
from register_analysis import *
registry['small_kappa']=(4,'analysis','E08 各口径只改变公共重叠的比较',[ident('dynamics'),ident('finite'),A],
    'oneSmoke oneFactor1 oneReadback1','finite.cpp overlap_only.py overlap_audit.py register_overlaps.py',
    '13 arms, 32 common streams, starting at 121301. Four control echoes match all saved bytes. A, step sizes and V grouping fixed.','overlap-only.md')
if __name__=='__main__':make('small_kappa')
