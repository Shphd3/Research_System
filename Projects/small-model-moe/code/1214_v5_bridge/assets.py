"""Add only objects this experiment actually saved; keep the catalog byte-preserving."""
import json,sys,os,tempfile,hashlib,datetime
from pathlib import Path
from natural_stream import WORK,BASE,sha,dump
SYS=Path(os.environ['SYS']);CODE=Path(__file__).resolve().parent
LINE=SYS/'research/small-model-moe/main'
def register(tag,title,category,kind,parents,paths,code,metadata,pointer):
    assert all(Path(x).exists() for x in paths+code+[pointer]),[x for x in paths+code+[pointer] if not Path(x).exists()]
    results=WORK/'assets';results.mkdir(exist_ok=True)
    def hashes(seq):return {str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in seq}
    man=results/f'{tag}.json'
    if not man.exists():dump(man,dict(id=tag,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parents=parents,
        identity=metadata,code=hashes(code),source=str(pointer),files=hashes(paths)))
    a=json.load(open(man))
    assert a['files']==hashes(paths) and a['code']==hashes(code)
    keyfile=SYS/'assets/catalog.json';s=keyfile.read_text(); cat=json.loads(s)
    ids=[x['id'] for x in cat['assets']];assert set(parents)<=set(ids),set(parents)-set(ids)
    if tag in ids:raise ValueError('duplicate ID')
    obj=dict(id=tag,title_cn=title,category=category,kind=kind,payload_status='SOURCE_FILES_PRESENT',projects=['small-model-moe'],required_projects=[],
       storage_owner='MoE_Router',identity=dict(parents=parents,manifest_sha256=sha(man),**metadata),source_paths=[str(pointer.relative_to(SYS)),str(man)],
       locations=[dict(path=str(p),expected='file',role=str(p.relative_to(WORK)),required=True,probes=[]) for p in [man]+paths])
    header='  "assets": [\n';assert s.count(header)==1
    new=s.replace(header,header+'    '+json.dumps(obj,ensure_ascii=False,separators=(',',':'))+',\n',1)
    assert json.loads(new)['assets'][1:]==cat['assets']
    newfile=keyfile.parent/('.catalog.'+tag+'.tmp')
    newfile.write_text(new);assert keyfile.read_text()==s
    os.replace(newfile,keyfile)
    print('registered',tag)
if __name__=='__main__' and sys.argv[1]=='natural':
    register('data_e05_lexical_repeat_20261214','E05 DCLM 字面关系线索与复现位置索引','dataset','fixed_document_index',
      ['dclm_pair_v1','data_dclm_global01_local0_shard1_jsonl_20261121','tokenizer_qwen3_0p6b_base_official_a5'],
      sorted((WORK/'stream').glob('*')),[CODE/'natural_stream.py',CODE/'env.sh'],
      dict(interface='train.npz and hold.npz positions are uint32 token offsets in the paired DCLM views, not strings. First 2^26 raw token slots per split. Original NLL targets. Distances 8..127. See check.json and frequency.csv.',status='lexical proxy only',resume='NOT_APPLICABLE'),LINE/'explore/1214_v5_bridge/log.md')
