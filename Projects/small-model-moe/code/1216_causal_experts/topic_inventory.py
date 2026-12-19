"""Check the nine English Wikipedia sources against the actual gz archives. Do not unpack files."""
from util import *
import tarfile,re
from collections import Counter
from real_results import dump

ID='m2d2_wikipedia_3x3'
BASE=Path(next(a for a in json.load(open(REPO/'assets/catalog.json'))['assets'] if a['id']==ID)['locations'][0]['path'])
TOPICS=sorted(f.name.removesuffix('.tar.gz') for f in BASE.glob('*.tar.gz'))
assert len(TOPICS)==9 and set(Counter(i.split('__')[0] for i in TOPICS).values())=={3}
def source(key,s):return BASE.parent/'extracted'/key/(s+'.txt')
def read_docs(path):
    # The plain-text archive uses three or four newlines between records.
    blob=path.read_text('utf-8')
    for m in re.finditer(r'(?s)(?:\A|\n{3,})(.+?)(?=\n{3,}|\Z)',blob):
        v=m.group(1).strip()
        if not v:continue
        yield m.start(1),v

def ident(v):
    return hashlib.sha256(' '.join(v.lower().split()).encode('utf-8')).digest()

def scan():
    out=ROOT/'m2d2_audit'
    out.mkdir()
    archives={};records={};seen={};texts={}
    for k in TOPICS:
        p=BASE/(k+'.tar.gz')
        archives[str(p)]=sha(p)
        with tarfile.open(p) as tf:
            paths=[f'{k}/{s}.txt' for s in ('train','valid','test')]
            assert set(x.name for x in tf if x.isfile())==set(paths)
            for path in paths:
                raw=BASE.parent/'extracted'/path
                h=hashlib.sha256()
                with tf.extractfile(path) as f:
                    for t in iter(lambda:f.read(4194304),b''):h.update(t)
                assert h.hexdigest()==sha(raw)
                records[str(raw)]=h.hexdigest()
        print('verified',k,flush=True)
    counts=[]
    for split in ('test','valid','train'):
        for k in TOPICS:
            f=source(k,split)
            n=pages=multi=prefix=empty=overlap=other=chars=length=title=0
            for _,x in read_docs(f):
                n+=1;chars+=len(x)
                pages+=int('\n\n' in x)
                hdr=x.split('\n',1)[0]
                title+=int(len(hdr)<=140 and '\n\n' in x)
                h=ident(x)
                if h in seen:
                    overlap+=1;other+=int(seen[h]!=split)
                else:seen[h]=split
                q=ident(x[:1200])
                if q in texts:prefix+=1
                else:texts[q]=split
                length+=len(x)>=900;multi+=int(len(x)>=2400)
            counts.append(dict(split=split,topic=k,records=n,bytes=f.stat().st_size,chars=chars,looks_headed=title,paragraph=pages,
                    chars900=length,chars2400=multi,duplicate=overlap,across=other,prefix1200=prefix))
            print(counts[-1],flush=True)
    dump(out/'counts.csv',counts)
    shutil.copy(HERE/'topic_inventory.py',out)
    seal(out,dict(source=ID,raw=archives,paths=records,topics=TOPICS))
if __name__=='__main__':scan()

