"""Append a verified family without rewriting other catalog entries."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,os,hashlib,subprocess,fcntl
R=Path('/data/250010109/MoE_Router/experiments/1216_fact_acquisition')
V=R/'prepare/v01'
proto=Path('research/small-model-moe/main/experiments/12_attention_update_allocation/E10_fact_acquisition/protocol.md')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def member(p):return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
def register(kind,tag,root,files,info):
    key=f'{kind}_e10_artist_{tag}_20261216'
    m=R/'registry'/(key+'.json')
    with ThreadPoolExecutor(6) as pool:members=list(pool.map(member,sorted(files)))
    assert members and all(x['bytes'] for x in members)
    identity=dict(id=key,protocol=str(proto),protocol_sha256=sha(proto),parents=(V/'inputs.txt').read_text().split(),**info)
    if kind!='dataset':identity['parents'].append('dataset_e10_artist_streams_v01_20261216')
    obj=dict(**identity,members=members)
    if m.exists():assert json.load(open(m))==obj
    else:m.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    ck=kind=='checkpoint'
    e=dict(id=key,category=kind,title_cn='E10 电影导演习得 '+tag,kind='attention_delta' if ck else 'film_'+kind,payload_status='MODEL_STATE_PRESENT' if ck else 'ARRAY_FILES_PRESENT',projects=['small-model-moe'],required_projects=[],storage_owner='MoE_Router',identity=dict(manifest=str(m),sha256=sha(m),count=len(members),**identity),locations=[dict(path=str(root),expected='directory',probes=[dict(path=str(k),expected='file') for k in [m,members[0]['path'],members[-1]['path']]])])
    c=Path('assets/catalog.json')
    with c.open('r+') as fo:
        fcntl.flock(fo,fcntl.LOCK_EX)
        txt=fo.read(); d=json.loads(txt)['assets']
        prior=[x for x in d if x['id']==key]
        if prior:assert prior==[e]
        else:
            i=txt.index('[',txt.index('"assets"'))+1
            new=txt[:i]+'\n    '+json.dumps(e,ensure_ascii=False,separators=(',',':'))+','+txt[i:]
            assert json.loads(new)['assets'][1:]==d and c.read_text()==txt
            fo.seek(0);fo.write(new);fo.truncate()
    print(key,len(members))
    subprocess.run([sys.executable,'tools/check_assets.py','--strict','--asset',key],check=True)
if __name__=='__main__' and sys.argv[1]=='data':
    register('dataset','streams_v01',V,[p for p in V.iterdir() if p.is_file()],dict(view='Qwen3-0.6B-Base, 10 x 12 movies, native 65-token documents. Fixed order over 72 updates. No model outputs.',producer=member(Path(__file__).with_name('prepare.py'))))

if __name__=='__main__' and sys.argv[1]=='smoke':
    tag=sys.argv[2];root=R/'smoke'/tag;ver=R/'smoke/release'/tag
    common=dict(job=sys.argv[3],source=str(ver),version=sha(ver/'code.sha256'),consumption='effective next-token predictions',base='Qwen3-0.6B-Base FP32 L19 O, 16/8 native',loader='core.py Branch.restore',evidence=str(root/'smoke.json'))
    sm=json.load(open(root/'smoke.json'))
    assert len(sm['checks'])==8 and sm['passed']
    saved=list(root.glob('*/checkpoints/*.pt'))
    assert len(saved)==16
    register('checkpoint','smoke_'+tag,root,saved,dict(**common,milestones=[[2,2048],[4,4096]],payload='D B opt step tokens RNG doc_cursor tab, mock, 2 to 4 replay exact in each arm',boundary='engineering only'))
    folder=root/'entry'
    if (folder/'eligibility.json').exists():
        key='entry_'+tag
        register('analysis',key,folder,list(folder.glob('*.json')),dict(**common,boundary='frozen dev baseline, no confirm access',roles='tables with no answers plus separate assessment files'))
        elig=json.load(open(folder/'eligibility.json'))
        if elig['eligible']:
            (R/'registry/dev-gate.json').write_text(json.dumps(dict(ready=True,asset='analysis_e10_artist_'+key+'_20261216',entry=str(folder)),indent=2))

