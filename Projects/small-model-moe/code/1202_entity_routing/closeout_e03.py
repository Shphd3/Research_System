"""Verify E03 artifacts and package the report, evidence tables and data."""
import csv
import hashlib
import json
import posixpath
import re
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from PIL import Image
from data_panel import ROOT as DATA

RUN=DATA.parent
RESULTS=RUN/'results'
CODE=Path(__file__).resolve().parent
REPO=CODE.parents[3]
FORMAL=REPO/'research/small-model-moe/main/experiments/03_spectral_attention_training/E03_entity_routing'
SEEDS=(17,29,43)
MICRO=('G1','G2','G3','G4','G4free','G5gate','G5cluster','G6oracle','G6gate','G6cluster')
QWEN=('shared','readout','oracle','gate','random_oracle','random_gate')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**22),b''):h.update(x)
    return h.hexdigest()


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


def assets():
    payload=[];seen=[]
    def add(p,name,hook,config):
        assert p.is_file() and p.stat().st_size>0 and config.exists(),p
        payload.append(dict(id='e03_entity_'+name,category='checkpoint',title_cn=name,
                            payload_status='MODEL_STATE_PRESENT',locations=[dict(path=str(p),expected='file')],
                            sha256=sha(p),bytes=p.stat().st_size,interface=hook,parent_config=str(config)))
        seen.append(dict(id=name,path=str(p),config=str(config),sha256=payload[-1]['sha256'],bytes=p.stat().st_size))
    for a in MICRO:
        for s in SEEDS:
            folder=RESULTS/'micro'/f'{a}_{s}';r=json.loads((folder/'complete.json').read_text())
            add(folder/'model.pt',f'micro_{a.lower()}_{s}','10 layers, width 256, 4 heads, query-position routing, frozen terminal evaluation',folder/'config.json')
            assert r['checkpoint_sha256']==seen[-1]['sha256']
            if a=='G5cluster':add(folder/'cluster_encoder.pt',f'cluster_encoder_{s}','producer frozen at 200 steps with cluster_fit.npz; mean and four spherical centroids',folder/'config.json')
    for s in SEEDS:
        folder=RESULTS/'qwen'/f'course_{s}';r=json.loads((folder/'result.json').read_text())
        add(folder/'adapter.pt',f'qwen_course_{s}','6 QKV updates of rank 16 in layers L12–17; pretrained base frozen',folder/'config.json')
        assert r['checkpoint_sha256']==seen[-1]['sha256']
        ex=RESULTS/'qwen'/f'experts_{s}'
        for a in QWEN:add(ex/a/'model.pt',f'qwen_{a}_{s}',f'{a} on course {s}; L12–17 decision query or final readout',ex/'config.json')
    add(DATA/'routing_probes.pt','frozen_route_probes','frozen 0.6B L13 last answer prefix, 4 families, training high- and mid-frequency shells only',DATA/'probe_feature_lineage.json')
    catalog=RUN/'receipts/outputs_catalog.json';dump(catalog,dict(schema_version=1,projects=[],assets=payload))
    subprocess.run([sys.executable,str(REPO/'tools/check_assets.py'),'--catalog',str(catalog),'--strict','--output',str(RUN/'receipts/outputs_access.json')],check=True,stdout=subprocess.DEVNULL,cwd=REPO)
    with (RESULTS/'checkpoint_inventory.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(seen[0]));w.writeheader();w.writerows(seen)


def package():
    quality=[]
    names=['fig1_micro_learning_efficiency','fig2_yoco_spectral_dynamics','fig3_routing_heatmaps','fig4_qwen_transfer_distance']
    for stem in names:
        png=RESULTS/(stem+'.png');pdf=png.with_suffix('.pdf')
        with Image.open(png) as im:
            im.load()
            assert min(im.size)>1050 and min(im.info['dpi'])>299, (im.size,im.info)
            assert sum(hi-lo for lo,hi in im.convert('RGB').getextrema())>100
            quality.append(dict(name=stem,pixels=im.size,dpi=im.info['dpi'],png_sha256=sha(png),pdf_sha256=sha(pdf)))
        assert pdf.read_bytes().startswith(b'%PDF-')
    dump(RUN/'receipts/figure_checks.json',quality)
    datazip=RUN/'E03_entity_panel.zip'
    with zipfile.ZipFile(datazip,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(DATA.iterdir()):
            if (p.suffix in ('.md','.npz','.json','.jsonl','.csv')) and 'hidden' not in p.stem and 'feature_cache' not in p.stem and p.is_file():
                z.write(p,'data/'+p.name)
    bundle=RUN/'E03_report_and_evidence.zip'
    files={p for p in RESULTS.glob('*') if p.is_file() and p.suffix in ('.md','.csv','.png','.pdf')}
    for folder in ('qwen','micro','micro/analysis','independent_controls'):
        for p in (RESULTS/folder).glob('*'):
            if p.is_file() and p.suffix in ('.csv','.md','.json','.jsonl'):files.add(p)
    for p in DATA.glob('*'):
        if p.is_file() and (p.suffix in ('.md','.json') or p.name.startswith('routing_') and p.suffix=='.csv'):files.add(p)
    for p in (RUN/'receipts').glob('*'):
        if p.is_file() and p.name in ('figure_checks.json','execution_certificate.md','outputs_catalog.json','input_assets.json','outputs_access.json','data_panel_strict.json','checkpoint_reloads.csv'):files.add(p)
    for p in RESULTS.glob('micro/*/*'):
        if p.name in ('config.json','curves.csv','test_summary.csv','updates.csv','complete.json'):files.add(p)
    for p in RESULTS.glob('qwen/*/*'):
        if p.name in ('config.json','result.json','validation.json','testing.json'):files.add(p)
    entries={p.resolve():str(p.relative_to(RUN)) for p in files}
    for p in [*CODE.glob('*.py'),*CODE.glob('*.sh')]:
        entries[p.resolve()]='code/'+p.name
    main=FORMAL.parents[2]
    previous_sae=RUN.parent/'1202_twohop_sae_routing'/'sae-clustering-attention.html'
    for p in (FORMAL/'protocol.md',FORMAL/'summary_cn.md',FORMAL/'detailed_cn.md',
              main/'explore/1202_entity_routing/log.md',main/'problem_anchors/03_spectral_attention_training/anchor_cn.md'):
        entries[p.resolve()]='research/'+str(p.relative_to(main))
    entries[previous_sae.resolve()]='previous_E02/'+previous_sae.name
    def portable_text(p, archived_path):
        def replace(match):
            href, separator, fragment=match.group(1).partition('#')
            if not href or '://' in href:return match.group(0)
            source=(p.parent/href).resolve()
            if source not in entries:return match.group(0)
            target=posixpath.relpath(entries[source],posixpath.dirname(archived_path) or '.')
            return ']('+target+separator+fragment+')'
        return re.sub(r'\]\(([^)\n]+)\)',replace,p.read_text())
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p,member in sorted(entries.items()):
            if p.suffix=='.md':
                z.writestr(member,portable_text(p,member))
            else:
                z.write(p,member)
        z.writestr('README.md','# E03 实体检索实验\n\n[四项判决及四图](results/summary_1203_cn.md) · [全部模型与区间](results/comparisons_1203_cn.md) · [八道原题](results/cases_1203_cn.md) · [方法与规模](results/methods_1203_cn.md) · [数据审计](data/data_audit.md) · [复核清单](receipts/execution_certificate.md)\n\n训练、验证和测试原始档案以及分词张量在配套 E03_entity_panel.zip 中，可解压至同一目录。逐题预测和模型权重留在运行盘，仓内清单提供对应路径、配置和权重哈希。此前查表任务的 SAE 网页收在 previous_E02 目录。\n')
    for p in (datazip,bundle):
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    dest=Path('/mnt/data');dest.mkdir(parents=True,exist_ok=True)
    for p in (datazip,bundle,RESULTS/'summary_1203_cn.md',RESULTS/'cases_1203_cn.md',previous_sae):
        shutil.copyfile(p,dest/p.name)
    for name in names:shutil.copyfile(RESULTS/(name+'.png'),dest/(name+'.png'))
    dump(RUN/'receipts/delivery.json',{p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (datazip,bundle,RESULTS/'summary_1203_cn.md',RESULTS/'cases_1203_cn.md')})

if __name__=='__main__':
    assets()
    package()
