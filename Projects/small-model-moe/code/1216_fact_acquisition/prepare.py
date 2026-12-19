"""E10. No model access. Blind candidate pass and then freeze reviewed panel."""
import os,json,csv,re,gzip,sys,unicodedata,hashlib,itertools
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
oldcode=HERE.parent/'1210_common_tail_attention_overlap'
sys.path.insert(0,str(oldcode))
from prepare_panel import SENTENCES,stable,digest
cfg=json.loads((oldcode/'config.json').read_text())
model=Path(cfg['tokenizer']); base=Path(cfg['run_root']); src=base/'source'
V=Path(os.environ['V'])
inp=base.parent/'1215_attention_update_allocation/inputs'
assert digest(model/'tokenizer.json')==cfg['tokenizer_sha256']
tok=Tokenizer.from_file(str(model/'tokenizer.json'))
def enc(x):return tok.encode(x,add_special_tokens=False).ids
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def wb(x):return r'(?<!\w)'+re.escape(norm(x))+r'(?!\w)'
def save(path,rows):
    with (V/path).open('w') as f:
        for r in rows:print(json.dumps(r,ensure_ascii=False),file=f)
def js(path,data): (V/path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def tab(path,cols,rows):
    with (V/path).open('w') as f:
        w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
meta=json.load(open(src/'upstream_manifest.json'))
qa=list(csv.DictReader(open(src/'test.tsv'),delimiter='\t'))
assert [r['id'] for r in qa]==meta['dataset']['selection']['ordered_ids']
qaid={r['id']:r for r in qa}
old=[json.loads(x) for x in open(base/'panel/panel.jsonl')]
ot=[x['target'] for x in old if x['order']==0]
assert len(ot)==len({x['page_id'] for x in ot})==540
oldpages={x['page_id'] for x in ot}
assert oldpages=={x[k]['page_id'] for x in old for k in ['target','competitor']}
olds={qaid[x['fact']]['subj_id'] for x in ot}
oldo={x['obj_id'] for x in ot}
def names(r):return {norm(x) for x in [r['obj']]+json.loads(r['o_aliases']) if x}
oldnames=set().union(*(names(qaid[x['fact']]) for x in ot))
def extract(r,a):
    if not a or a['status']!='ok':return 'unavailable'
    if a['page_id'] in oldpages or r['subj_id'] in olds:return 'old_page_or_work'
    title=re.sub(r'\s+\([^()]*\)$','',a['title']).strip()
    answer=r['obj'].strip()
    if not title or not answer or re.search(wb(answer),norm(title)):return 'ambiguous'
    err='title_year_cue_name'
    for pi,p in enumerate(a['paragraphs'][:8]):
        for s in SENTENCES.split(p.strip()):
            text=norm(s)
            th=list(re.finditer(wb(title),text));year=list(re.finditer(r'\b[0-9]{4}\b',text))
            an=list(re.finditer(wb(answer),text));cu=list(re.finditer(wb('directed by'),text))
            if not (len(th)==len(year)==len(an)==len(cu)==1):continue
            if not(th[0].end()<=year[0].start()<cu[0].start() and 1888<=int(year[0][0])<=2026 and text[cu[0].end():an[0].start()]==' '):continue
            m=re.search(r'(?i)\bdirected\s+by(?=\s)',s)
            if not m or re.match(r'\s*(?:&|and\b(?!\s+(?:produced|written|starring|based|featuring|released|starr?ed|co-|edited|distributed|adapted|filmed|composed|shot|made|scripted|animated|is|was|also|stars|with|it)\b))',text[an[0].end():]):
                err='possible_multiple';continue
            prefix=s[:m.end()];start=m.end()+len(s[m.end():])-len(s[m.end():].lstrip())
            end=next((i for i in range(start+1,len(s)+1) if norm(s[start:i])==norm(answer)),None)
            if end is None: err='span';continue
            name=s[start:end]; ids=enc(s); nam=enc(' '+name); pre=enc(prefix)
            if not (12<=len(ids)<=65 and 1<=len(nam)<=8):err='tokens';continue
            if ids[:len(pre)+len(nam)]!=pre+nam:err='bpe_alignment';continue
            y=year[0][0]
            return dict(fact=r['id'],page_id=a['page_id'],revision_id=a['revision_id'],paragraph_index=pi,url=a['url'],subj_id=r['subj_id'],obj_id=r['obj_id'],title=title,year=y,sentence=s,prefix=prefix,answer=name,span=[start,end],byte_span=[len(s[:i].encode()) for i in [start,end]],tokens=ids,name_ids=nam,aliases=json.loads(r['possible_answers']),A=f'The {y} film {title} was directed by',B=f'Who directed the {y} film {title}?\nAnswer:')
    return err
def films():
    assert digest(src/'popqa_contexts.jsonl.gz')==meta['corpus']['sha256']
    ds=[x for x in qa if x['prop']=='director']
    needed={x['s_wiki_title'] for x in ds}; articles={}
    for line in gzip.open(src/'popqa_contexts.jsonl.gz','rt'):
        a=json.loads(line)
        if a['requested_title'] in needed:articles[a['requested_title']]=a
    err={};pool=[];ds.sort(key=lambda r:stable('E10v01',r['id']))
    review=json.loads((HERE/'blind.json').read_text()) if (HERE/'blind.json').exists() else {}
    seen=[set() for _ in range(4)];admitted=[];anames=set()
    for r in ds:
        i=r['id'];x=extract(r,articles.get(r['s_wiki_title']))
        if isinstance(x,str):err[i]=x;continue
        if i in review:err[i]='blind_'+review[i];continue
        uid=x['page_id'],x['subj_id'],(norm(x['title']),x['year']),x['obj_id']
        if any(a in b for a,b in zip(uid,seen)):err[i]='duplicate';continue
        for a,b in zip(uid,seen):b.add(a)
        ns=names(r)
        if ns&oldnames or x['obj_id'] in oldo:err[i]='old_answer';continue
        if ns&anames:err[i]='director_alias';continue
        anames.update(ns);pool.append(x)
        if len(admitted)>=120:err[i]='reserve';continue
        def cross(a,b):return any(re.search(wb(b[k]),norm(a['sentence'])) for k in ('answer','title'))
        if any(cross(x,y) or cross(y,x) for y in admitted):err[i]='cross_mention';continue
        admitted.append(x)
    save('screen.jsonl',pool);save('selected.jsonl',admitted)
    tab('exclusions.csv','id reason',err.items())
    print('director',len(ds),'retained',len(admitted),'pool',len(pool),Counter(err.values()))
    js('screen_counts.json',dict(director=len(ds),retained=len(admitted),exclusions=Counter(err.values())))
    assert len(ds)==len(admitted)+len(err)
    return admitted
if __name__=='__main__' and sys.argv[1]=='screen':films()

def rng(seed,purpose,r=0,u=0):
    return np.random.Generator(np.random.PCG64(int(stable('E10',seed,purpose,r,u)[:16],16)))
def words(x):return re.findall(r'\w+',norm(x))
def octets(x):
    w=words(x)
    return set(zip(*(w[i:] for i in range(8))))
def freeze():
    films=[json.loads(x) for x in open(V/'selected.jsonl')]
    assert len(films)==120
    tab('review.csv','id disposition reason',[(f['fact'],'keep','title_year_single_director_complete') for f in films]+[(k,'drop',v) for k,v in json.load(open(HERE/'blind.json')).items()])
    common={s:[x['target'] for x in old if x['order']==0 and x['split']=='common_'+s] for s in ('fit','eval')}
    diagnosis={s:[{k:r[k] for k in ('group','order','prompt','fact','target','competitor')} for r in old if r['split']=='tail_'+s and r['stratum']=='director'] for s in common}
    print('old',[(s,len(common[s]),len(diagnosis[s])) for s in common])
    seeds=[1216101,1216102]+list(range(1216201,1216209))
    for i,x in enumerate(films):x.update(seed=seeds[i//12],slot=i%12)
    save('facts.jsonl',films);js('roles.json',dict(seeds=seeds,dev=seeds[:2],confirm=seeds[2:],old=common,relation=diagnosis))
    assert all(len({x[k] for x in films})==120 for k in ('obj_id','subj_id','page_id','fact','answer'))
    assert digest(base/'panel/panel.jsonl')==digest(inp/'panel.jsonl')
    for line in open(inp/'identity.sha256'):
        sha,k=line.split();assert digest(inp/k)==sha,k
    ds=list(csv.DictReader(open(inp/'documents.csv')))
    assert len(ds)==len({x['doc'] for x in ds})==len({x['text_sha256'] for x in ds})==53248
    directors=[x for x in ot if x['prop']=='director']
    labels={norm(x['answer']) for x in directors+films}
    titles=[(norm(x['title']),x['year']) for x in films]+[(norm(x['subject']),re.findall(r'\b\d{4}\b',x['sentence'])) for x in directors]
    long={x for x,_ in titles if len(words(x))>1}
    short={x for x,_ in titles if len(words(x))<=1}
    shortyear=defaultdict(set)
    for name,y in titles:shortyear[name].update([y] if isinstance(y,str) else y)
    pairs={(norm(x['subject']),norm(x['answer'])) for x in common['fit']+common['eval']}
    needles=labels|long|short|set(itertools.chain.from_iterable(pairs))
    index=defaultdict(list)
    for n in needles:
        if words(n):index[words(n)[0]].append((n,re.compile(wb(n))))
    overlap=set().union(*(octets(x['sentence']) for x in films))
    def check(txt):
        t=norm(txt);w=set(words(t))
        hit={n for k in w for n,p in index[k] if p.search(t)}
        if hit&labels:return 'director'
        if hit&long or any(shortyear[x]&w for x in hit&short):return 'title'
        if hit and any(a in hit and b in hit for a,b in pairs):return 'old'
        if octets(txt)&overlap:return 'shared8'
        return ''
    seen=set(); chosen={}; audit=[]; arr={}; amb=[]
    for s,n in [('sae_fit',0),('build',11520),('sae_dev',256),('replicate',256)]:
        a=np.load(inp/f'input_{s}.npz');ids=a['qwen3']
        rows=sorted([x for x in ds if x['split']==s],key=lambda r:int(r['position']))
        assert np.array_equal(a['docs'],[int(x['doc']) for x in rows])
        assert ids.shape==(len(rows),65)
        assert all(hashlib.sha256(t[:64].astype('<i4').tobytes()).hexdigest()==r['qwen3_sha256'] for t,r in zip(ids,rows))
        if not n:
            seen.update(t.tobytes() for t in ids);continue
        vs=[]
        for r in sorted(rows,key=lambda r:stable('E10bg',r['doc'])):
            t=ids[int(r['position'])];txt=tok.decode(t.tolist(),skip_special_tokens=False)
            why='duplicate' if t.tobytes() in seen else check(txt)
            seen.add(t.tobytes());audit.append((s,r['doc'],why or ('accept' if len(vs)<n else 'reserve')))
            if why:continue
            if len(vs)<n:
                vs.append(int(r['doc']));arr[r['doc']]=t
                if len(amb)<10 and set(words(txt))&short:amb.append([r['doc'],txt])
        print(s,len(vs),Counter(x[2] for x in audit if x[0]==s),flush=True)
        chosen[s]=vs
        assert len(vs)==n
    tab('web.csv','split doc action',audit);js('web_ids.json',chosen);js('spot.json',amb)
    np.savez(V/'web.npz',ids=np.stack(list(arr.values())),docs=np.array(list(arr),dtype=int))
    for b,seed in enumerate(seeds):
        block=chosen['build'][1152*b:1152*(b+1)]
        movies=films[b*12:b*12+12]; batches=[]
        for step in range(1,73):
            r=(step+1)//2;u=1+(step-1)%2
            docs=[['film',x['slot'],len(x['tokens'])-1] for x in movies] if u==1 and r<=32 else []
            need=1024-sum(x[2] for x in docs)
            for d in block[(step-1)*16:step*16]:
                if not need:break
                docs.append(['web',d,min(need,64)]);need-=docs[-1][2]
            assert not need and sum(x[2] for x in docs)==1024
            rng(seed,'batch',r,u).shuffle(docs)
            batches.append(docs)
        js(f'{seed}.json',batches)
    paths=[V/k for k in ['facts.jsonl','roles.json','exclusions.csv','review.csv','web.npz','web_ids.json','web.csv','inputs.txt','screen.jsonl','frozen.sha256']+[str(i)+'.json' for i in seeds]]
    paths+=[inp.parent/'rep-r2/basis_o.pt',model/'tokenizer.json',model/'model.safetensors',model/'config.json',src/'test.tsv',src/'popqa_contexts.jsonl.gz',base/'panel/panel.jsonl',inp/'identity.sha256']
    (V/'streams.sha256').write_text(''.join(f'{digest(p)}  {p}\n' for p in paths))
if __name__=='__main__' and sys.argv[1]=='freeze':freeze()
