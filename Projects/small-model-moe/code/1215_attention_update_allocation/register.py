"""Add only finished, measured artifacts. Preserve all unrelated catalog text verbatim."""
import hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/data/250010109/MoE_Router/experiments/1215_attention_update_allocation')
REPO=Path('/data/250010109/Research_System')
REG=REPO/'assets/catalog.json'
E01='research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/protocol.md'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as fd:
        for b in iter(lambda:fd.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def add(key,title,paths,parents,scope,kind,jobs,category='checkpoint',snapshot=None):
    raw=REG.read_text()
    sel=json.loads(raw)['assets']
    if any(a['id']==key for a in sel):raise ValueError('already registered '+key)
    assert paths and all(p.is_file() and p.stat().st_size>0 for p in paths)
    rec=[]
    for p in sorted(set(paths)):
        r=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
        for candidate in ['result.json','warm.json','manifest.json']:
            if (p.parent/candidate).exists():
                log=p.parent/candidate
                r.update(meta=str(log),meta_sha256=sha(log))
                obj=json.loads(log.read_text())
                r.update({k:obj[k] for k in ['seed','steps','step','tokens','block','definition','rule','lr','form','mode','arm','train_count'] if k in obj})
                break
        rec.append(r)
    meta=ROOT/'registry'/f'{key}.json'
    meta.parent.mkdir(exist_ok=True)
    data=dict(id=key,created=datetime.now(timezone.utc).isoformat(),scope=scope,parents=parents,jobs=jobs,
        protocol=E01,protocol_sha256=sha(REPO/E01),source=snapshot,member_count=len(rec),
        approved=str(ROOT/'registered/approval.sha256'),inputs=str(ROOT/'inputs/identity.sha256'),members=rec)
    with meta.open('x')as f:json.dump(data,f,indent=2,ensure_ascii=False)
    names=[str(meta),*(r['path'] for r in rec)] if len(rec)<=32 else [str(meta),rec[0]['path'],rec[len(rec)//2]['path'],rec[-1]['path']]
    row=dict(id=key,category=category,title_cn=title,kind=kind,payload_status='MODEL_STATE_PRESENT' if category=='checkpoint' else 'ARRAY_FILES_PRESENT',
        projects=['small-model-moe'],required_projects=[],storage_owner='MoE_Router',
        identity=dict(inputs=parents,protocol=E01,source=snapshot,members=len(rec),jobs=jobs,
                      manifest=str(meta),sha256=sha(meta),interface=scope),
        locations=[dict(expected='directory',path=str(ROOT),probes=[dict(expected='file',path=t)for t in names])])
    marker='"assets": [\n'
    text=raw.replace(marker,marker+'    '+json.dumps(row,ensure_ascii=False,separators=(',',':'))+',\n',1)
    assert json.loads(text)['assets'][1:]==sel
    assert REG.read_text()==raw
    REG.write_text(text)
    print('added',key,len(rec),sum(x['bytes']for x in rec))
if __name__=='__main__' and sys.argv[1:]==['inputs']:
    r=ROOT/'rep-r2'
    assert (r/'DONE').exists()
    add('analysis_a12_attention_qwen_20261215','Qwen3 L19 四种公共基底与 Qwen3.5 L23 词型置换',
        [*r.glob('basis_*.pt'),*r.glob('profiles_*.npz'),*r.glob('transfer_*.json'),ROOT/'inputs/pc2_probe.npz',ROOT/'inputs/pca_bases.npz',
          *(ROOT/'pc-r1').glob('*.npz')],
        ['model_qwen3_0p6b_base_official_a5','model_qwen35_2b_base','analysis_qwen_pair_l15_preqkv_sae_cluster_hypotheses_20261204'],
        'Frozen inputs and readouts. Zero-based Qwen3 L19 native QKVO U,V rank eight, dictionary by F/E/S/T/RND. Qwen3.5 L23 O output PC1/2, labels and signed means from disjoint fresh for replicate. No model resume.',
        'attention_direction_family',['pt-ybb46jhg','pt-0irk1pu2'],'analysis',['registered/pc-r1/code.sha256','registered/wave-r2/code.sha256','pc_vocab.py'])
