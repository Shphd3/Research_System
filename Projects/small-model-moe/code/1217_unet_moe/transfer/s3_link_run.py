"""One contrast at a time. Archive exact sources used by both the old and adapted version."""
import s3_route as r
import compact_run
from link import Link,source
import torch
import argparse
def config(item,cell,k,bundle):
    c=compact_run.compact_config(item,cell,source(k),bundle)
    c.update(mode=k,relay=k.split('_')[0])
    return c
def init():
    r.init()
    r.st.config=config
    r.st.coefficient=lambda mode:.01
    r.st.build=Link
    r.s.EXTRA_FILES.extend([r.SITE/'link.py',r.SITE/'s3_link_run.py'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('data')
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--cells',nargs='+',default=r.st.CELLS)
    args=p.parse_args()
    init()
    torch.set_float32_matmul_precision('highest')
    r.s.suite(args.name,args.data,args.arms,args.cells,lr=.003)

