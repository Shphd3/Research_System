"""Read-back checks for the isolated offline publication. Recreate samples without using training GPUs."""
import sys,subprocess,hashlib,os,json,math,re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from urllib.parse import unquote
from collections import Counter
from csv import reader
ROOT=Path(__file__).resolve().parents[4]
FOLDER=ROOT/'daily_research_reports/1214/meeting_report/v5'
BASE=Path('/data/250010109/MoE_Router/experiments/1214_v5_bridge')
ARCH=FOLDER/'attention-v5.zip'
CHECK=FOLDER/'SHA256SUMS'
def h(content):
    return hashlib.sha256(content).hexdigest()
def tally(folder):
    def rows(k):
        return list(map(json.loads,(folder/(k+'.jsonl')).read_text().splitlines()))
    def generate(*args):
        return list(map(json.loads,subprocess.check_output([sys.executable,'-B','make_roster.py',*args],cwd=folder,text=True).splitlines()))
    assert sum(p.is_file() and p.name!='README.md' for p in folder.iterdir())==111
    count=0;nr=0
    for t in folder.glob('*.csv'):
        tab=reader(t.open())
        keys=next(tab)
        assert len(set(keys))==len(keys),t
        n=0
        for row in tab:
            assert len(row)==len(keys),t
            n+=1
        assert n>0,t
        count+=1;nr+=n
    for key,seed in [('roster-2560','17140'),('roster-fixed-2560','17240')]:
        x=rows(key)
        y=generate('--split','test','--seed',seed)
        assert x==y and len(x)==2560,key
        assert Counter(a['cluster'] for a in y)=={k:(1024 if k==0 else 64) for k in range(25)}
        assert all(len(a['records'])==32 and 1<=a['correct_index']<=32 for a in y)
    z=rows('roster-first-batch')
    y=generate('--split','train','--seed','17221','--step','1','--n','256')
    assert len(z)==len(y)==256
    for i,(a,b) in enumerate(zip(z,y)):
        assert a.pop('answer_code')==a['codes'][a['correct_index']-1]
        codes=a.pop('codes')
        assert len(codes)==32 and all(len(s)==32 and set(s)<=set('01') for s in codes)
        assert a==b,i
    assert sum(bool(a['cluster']) for a in z)==10
    badges=rows('badge-768')
    counts=Counter(a['partition'] for a in badges)
    assert counts==dict(train=384,test=192,dev=192) and len({a['id'] for a in badges})==768
    for split in counts:
        part=[a for a in badges if a['partition']==split]
        assert all(0<a['p_red']<1 and 0<a['p_blue']<1 and math.isclose(a['p_red']+a['p_blue'],1) for a in part)
        assert math.isclose(sum(a['group_probability']*a['within_group_weight'] for a in part),1)
    print('data OK',count,'tables',nr,'rows + 5120 roster test, 256 train, 768 badges')
def links(top):
    n=0
    for md in top.rglob('*.md'):
        for raw in re.findall(r'\[[^\]\n]*\]\(([^)\n]+)\)',md.read_text()):
            if raw.startswith(('https:','http:','#','mailto:')):continue
            path=(md.parent/unquote(raw.split('#')[0])).resolve()
            assert path.is_relative_to(top) and path.is_file(),(md,raw)
            n+=1
    print('offline local links OK',n)
def pack():
    listed=sorted(t for t in FOLDER.rglob('*') if t.is_file() and t not in (ARCH,CHECK))
    assert all(t.suffix in {'.jsonl','.json','.csv','.py','.html','.svg','.png','.pdf','.md','.pptx'} for t in listed)
    assert len(list((FOLDER/'figures').glob('*')))==90
    assert len(listed)==209,len(listed)
    CHECK.write_text(''.join(h(t.read_bytes())+'  '+t.relative_to(FOLDER).as_posix()+'\n' for t in listed))
    with ZipFile(ARCH,'w',ZIP_DEFLATED,compresslevel=7) as file:
        for path in [CHECK]+listed:
            file.write(path,path.relative_to(FOLDER.parent))
    with ZipFile(ARCH) as f, TemporaryDirectory(dir=BASE) as tmp:
        assert f.testzip() is None and len(f.namelist())==len(listed)+1
        assert set(f.namelist())=={p.relative_to(FOLDER.parent).as_posix() for p in [CHECK]+listed}
        f.extractall(tmp)
        root=Path(tmp)/'v5'
        assert (root/'SHA256SUMS').read_bytes()==CHECK.read_bytes()
        for line in CHECK.read_text().splitlines():
            code,k=line.split('  ',1)
            assert h((root/k).read_bytes())==code==h((FOLDER/k).read_bytes()),k
        links(root)
        tally(root/'data')
        print('zip OK, entries, size, sha256',len(f.namelist()),ARCH.stat().st_size,h(ARCH.read_bytes()))
if __name__=='__main__':
    if sys.argv[1:] == ['package']:pack()
    else:tally(FOLDER/'data')

