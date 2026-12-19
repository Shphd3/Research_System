"""Prepare the independent reading packet. Keep the day's other research untouched."""
from pathlib import Path
import csv,hashlib,zipfile,json,shutil,sys
from report_audit import sha,verify
src=Path(__file__).resolve().parent
home=src.parents[3]
work=home/'daily_research_reports/1216'
report=work/'meeting_report'/'condition_loop'
def filesunder(path,omit=()):
    allpaths=sorted(p for p in path.rglob('*') if p.is_file() and p not in omit)
    for p in allpaths:
        assert not p.is_symlink() and p.stat().st_size>0
        assert not any(k in ('__pycache__','.DS_Store','.git') for k in p.parts)
    return allpaths
def copy():
    dst=report/'source';dst.mkdir(exist_ok=True)
    for k in ['paper.py','plots.py','render.cjs','print_art.py','assemble.py','meeting.js','meeting.html','present.cjs','present.css','handout.cjs','handout.py','deck_check.py','check_meeting.cjs','report_audit.py']:
        shutil.copyfile(src/k,dst/k)
    print('source',str(dst))
def pack():
    res=verify(report,source=True)
    subset=report/'SHA256SUMS'
    names=filesunder(report,[subset])
    subset.write_text(''.join(sha(f)+'  '+str(f.relative_to(report))+'\n' for f in names))
    bundle=report.with_suffix('.zip')
    allfiles=names+[subset]
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in allfiles:z.write(f,arcname=f.relative_to(report.parent))
    with zipfile.ZipFile(bundle) as z:
        assert not z.testzip()
        assert len(z.namelist())==len(allfiles)
        for f in allfiles:
            assert hashlib.sha256(z.read(str(f.relative_to(report.parent)))).hexdigest()==sha(f)
    index=work/'SHA256SUMS'
    current=index.read_text()
    keep={}
    for row in current.splitlines():
        if not row.strip():continue
        digest,name=row.split('  ',1)
        if name.startswith('meeting_report/condition_loop/') or name=='meeting_report/condition_loop.zip':continue
        keep[name]=digest
    ours=allfiles+[bundle,work/'README_cn.md']
    for f in ours:keep[str(f.relative_to(work))]=sha(f)
    assert index.read_text()==current
    index.write_text(''.join(keep[k]+'  '+k+'\n' for k in sorted(keep)))
    assert all(keep[str(f.relative_to(work))]==sha(f) for f in ours)
    print('listed',len(ours),'files, zip',bundle.stat().st_size,'bytes,',sha(bundle))
if __name__=='__main__':
    if sys.argv[1]=='copy':copy()
    elif sys.argv[1]=='pack':pack()
    else:raise ValueError('expected copy or pack')
