"""Package only the discussion slides, notes and aggregate measurements."""
from readback import dest
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,re
base=['one-minute.pdf','meeting.pdf','meeting.pptx','notes.md','evidence.md','E06-batch.csv','E07-budget.csv','E08-sensitivity.csv','block-parameters.csv']
lst=base+[f'figures/{j:02d}.{ext}' for j in range(1,9) for ext in ['svg','png','pdf']]
def digest(x):return hashlib.sha256(x).hexdigest()
for k in ['notes.md','evidence.md']:
    for href in re.findall(r'\]\(([^\)]+)\)',(dest/k).read_text()):
        assert href.startswith('https://') or href in lst,href
checks={k:digest((dest/k).read_bytes()) for k in lst}
(dest/'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in checks.items()))
file=dest/'sgd-meeting.zip'
with ZipFile(file,'w',ZIP_DEFLATED,compresslevel=7) as z:
    for k in lst+['SHA256SUMS']:z.write(dest/k,'sgd/'+k)
with ZipFile(file) as z:
    assert not z.testzip()
    assert len(z.namelist())==34
    for k,v in checks.items():assert digest(z.read('sgd/'+k))==v
print('verified',len(lst),'files and checksum',file.stat().st_size)

