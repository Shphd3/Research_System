"""Build a small evidence index. Scientific eligibility follows the linked record, not path accessibility."""
import os,csv,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
E=ROOT/'research/small-model-moe/main/experiments/08_common_tail_attention_overlap'
B=Path('/data/250010109/MoE_Router/experiments/1214_v5_bridge')
W=ROOT/'daily_research_reports/1214/meeting_report/v5'
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def save(t,rows):
    assert rows
    with open(t,'w',newline='') as fp:
        f=csv.DictWriter(fp,list(rows[0]),lineterminator='\n')
        f.writeheader();f.writerows(rows)
def key(p):
    try:return str(Path(p).relative_to(ROOT))
    except ValueError:return str(p)
def js(p):return json.load(open(p))
def build(final):
    assets={r['id']:r for r in js(ROOT/'assets/catalog.json')['assets']}
    probes={}
    for path in sorted((ROOT/'assets/checks').glob('20261214*.json')):
        test=js(path)
        for a in test.get('assets',[]):
            if a.get('access_status')=='ACCESSIBLE':probes[a['id']]=path
    grouped={i:[] for i in range(5,10)}
    lines=[];count=0
    for path in sorted((B/'assets').glob('*.json')):
        name=path.stem;item=js(path);reg=assets[name];ident=item['identity'];parent=Path(item['source']);q=int(name.split('_')[1][1:]);r=reg['identity']
        assert name==item['id'] and digest(path)==r['manifest_sha256'] and parent.exists()
        assert item['parents']==r['parents'] and all(v in assets for v in r['parents'])
        for k,h in item['code'].items():
            assert digest(k)==h['sha256'],k
        for k,h in item['files'].items():
            p=Path(k);assert p.is_file() and p.stat().st_size==h['bytes']
            if p.stat().st_size<3000000:assert digest(p)==h['sha256'],p
        if 'index' in ident:
            idx=Path(ident['index']);assert digest(idx)==ident['file_index_sha256']
            entries=list(csv.DictReader(open(idx)))
            assert len(entries)==ident['files']
            for f in entries:
                p=B/f['path'];assert p.stat().st_size==int(f['bytes']),p
                if p.stat().st_size<100000:assert digest(p)==f['sha256'],p
            count+=len(entries)
        else:count+=len(item['files'])
        if name not in probes:print('check needed',name)
        grouped[q].append(dict(asset_id=name,role=reg['category'],title=reg['title_cn'],input_ids=' '.join(item['parents']),
            produced_by=' '.join(key(v) for v in item['code']),contract=key(item['source']),origin=str(path),sha256=digest(path),
            index=ident.get('index',str(path)),count=ident.get('files',len(item['files'])),check=key(probes[name]) if name in probes else '',
            access='ACCESSIBLE' if name in probes else 'UNKNOWN',eligibility='See detailed.md for retained diagnostics and failures',interface=ident['interface']))
        if final:assert name in probes,name
    for i,rows in grouped.items():
        d=next(E.glob(f'E{i:02d}_*'))
        if i==5:d=E/'E05_v5_bridge'
        save(d/'artifacts.csv',rows)
    root=Path(__file__).parent
    for pat in ['*.py','*.cpp','*.cjs','*.css','*.sh','*.html']:
        for p in sorted(root.glob(pat)):lines.append(digest(p)+'  '+p.name)
    (root/'SHA256SUMS').write_text('\n'.join(sorted(lines,key=lambda s:s[66:]))+'\n')
    print('indexed families and files',sum(map(len,grouped.values())),count)
    print('files per owner', {k:len(v) for k,v in grouped.items()})
if __name__=='__main__':build(len(sys.argv)>1)
