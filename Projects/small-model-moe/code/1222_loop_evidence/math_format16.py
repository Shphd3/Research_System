"""Canonical Markdown for working copies. Never change the original digest or prespecified text."""
import csv,hashlib,os,re
from pathlib import Path
from io import StringIO

def canonical(body):
    s=body.decode()
    s=re.sub(r'^\$\$\n(.*?)\n\$\$$',lambda m:'\\[\n'+m[1]+'\n\\]',s,flags=re.M|re.S)
    s=re.sub(r'\$([^$\n]+)\$',lambda m:'\\('+m[1]+'\\)',s)
    s=s.replace(r'N^\\top B s=0',r'N^\top B s=0')
    return s.encode()

def sha(b):return hashlib.sha256(b).hexdigest()
def paths(log):
    return [log.parent.parent/'problem_anchors/10_loop_mechanisms/H16_loop_evidence/anchor_cn.md']+[log/name for name in ['p4.md','p5_product.md','parts.md']]
def verify(log,out):
    snapshots=out/'pre_docs'
    with (log/'format_checks.csv').open() as fd: entries={row['file']:row for row in csv.DictReader(fd)}
    validated={}
    for f in paths(log):
        rec=entries[f.name];first=(snapshots/f.name).read_bytes()
        assert sha(first)==rec['recorded_sha256']
        source=f.read_bytes()
        assert source==canonical(first), f
        assert sha(source)==rec['canonical_sha256']
        validated[f]=first
    return validated
if __name__=='__main__':
    log=Path(os.environ['EV_LOG']);out=Path(os.environ['EV_OUT'])
    for path,raw in verify(log,out).items():print(path.name,len(raw),sha(raw))

