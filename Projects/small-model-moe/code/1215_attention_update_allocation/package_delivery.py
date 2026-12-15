"""Assemble the private offline handoff. Do not include any real-model state or source documents."""
import csv, hashlib, re, subprocess, tempfile, os, sys
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree
from register import REPO,ROOT,sha
from pathlib import Path

DAY=REPO/'daily_research_reports/1215'
BASE=DAY/'attention'
ARCHIVE=BASE/'1215_Attention拆分与长尾学习_复核包.zip'
OUT=BASE/'1215_Attention拆分与长尾学习.html'
review=ROOT/'reviews'
def allowed():
    files=[OUT,BASE/'README.md',BASE/'recheck_tables.py',BASE/'tables/README.md',BASE/'method/METHOD.md']
    for name in ('demo','tiny','world','split','packed'):
        files.append(BASE/'demo'/(name+'.py'))
    files.append(BASE/'demo/model.npz')
    for name in ('local_write','packed','attach_word'):
        files.append(BASE/'method'/(name+'.py'))
    svg=sorted((BASE/'figures').glob('*.svg'))
    tabs=sorted((BASE/'tables').rglob('*.csv'))
    assert len(svg)==12 and len(tabs)==108
    for p in svg:
        assert ElementTree.parse(p).getroot().tag.endswith('svg')
    files+=svg+tabs
    for f in files:
        assert f.is_file() and not f.is_symlink() and f.stat().st_size>0,f
        if f.suffix=='.py':assert sha(f)==sha(Path(__file__).parent/f.name)
        if f.suffix=='.npz':continue
        text=f.read_text(encoding='utf-8-sig')
        assert not any(x in text for x in ['/data/250010109/','/root/','/mnt/data/','file:///','pt-sydfw86c','PRIVATE KEY']),f
        if f.suffix=='.csv':
            with f.open(encoding='utf-8-sig',newline='') as stream:
                it=csv.reader(stream)
                columns=next(it)
                assert all(len(row)==len(columns)for row in it),f
        if f.suffix=='.md':
            for h in re.findall(r'\]\(([^)]+)\)',text):
                if '://'in h:continue
                ref=(f.parent/h.split('#')[0]).resolve()
                assert ref in files,(h,f)
    return sorted(files)
def seal():
    files=allowed()
    assert len(set(files))==len(files)
    items=files+[BASE/'SHA256SUMS']
    (BASE/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(BASE)}\n'for p in files))
    with ZipFile(ARCHIVE,'w',compression=ZIP_DEFLATED,compresslevel=8) as z:
        for p in items:z.write(p,str(p.relative_to(BASE)))
    print('Package members',len(items),'bytes',ARCHIVE.stat().st_size,'sha256',sha(ARCHIVE),flush=True)
    print('HTML bytes',OUT.stat().st_size,'sha256',sha(OUT),flush=True)
    with ZipFile(ARCHIVE)as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(str(f.relative_to(BASE))for f in items)
        with tempfile.TemporaryDirectory(prefix='kit_check_',dir=review) as folder:
            z.extractall(folder)
            env={**os.environ,'PYTHONPATH':'/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages',
                  'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
            def run(*args):
                return subprocess.check_output([sys.executable,'-B',*args],text=True,env=env,cwd=folder)
            print(run('recheck_tables.py'),flush=True)
            for cell,verdict in [('80','brush'),('84','compass')]:
                r=run('demo/demo.py','--cell',cell,'--form','3')
                assert verdict in [l for l in r.splitlines()if l.startswith('local1')][0]
                print(r,flush=True)
            run('-c','from method.attach_word import use_wordcal;from method.packed import PackedTop1')
    subprocess.run(['unzip','-tqq',str(ARCHIVE)],check=True)
    print('Extraction, digests, CSV, controls, two CPU replays and method imports OK')
if __name__=='__main__':seal()
