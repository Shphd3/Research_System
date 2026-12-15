"""Check E04 registered inputs, trained states, figures, portable reports and evidence archives."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import posixpath
import re
import shutil
import subprocess
import sys
import zipfile
from PIL import Image

RUN=Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency')
OUT=RUN/'results'
REC=RUN/'receipts'
CODE=Path(__file__).resolve().parent
REPO=CODE.parents[3]
MAIN=REPO/'research/small-model-moe/main'
FORMAL=MAIN/'experiments/03_spectral_attention_training/E04_efficiency'
FIGS=['fig1_qwen_data_efficiency_curves','fig2_router_entropy_and_wiki_budget','fig3_micro_hop1_and_yoco_phase']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as fp:
        for chunk in iter(lambda:fp.read(4194304),b''):h.update(chunk)
    return h.hexdigest()
def load(p):return json.loads(p.read_text())
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def verify_catalog(name,entries):
    manifest=dict(schema_version=1,projects=[],assets=entries)
    key=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:12]
    catalog=REC/f'{name}_{key}_catalog.json'
    access=REC/f'{name}_{key}_strict.json'
    if not catalog.exists():dump(catalog,manifest)
    if not access.exists():
        subprocess.run([sys.executable,str(REPO/'tools/check_assets.py'),'--catalog',str(catalog),'--strict','--output',str(access)],check=True,stdout=subprocess.DEVNULL,cwd=REPO)
    dump(REC/(name+'_latest.json'),dict(catalog=catalog.name,strict=access.name,sha256=sha(access)))

def panels():
    assets=[]
    for d in sorted(RUN.glob('data_qwen*')):
        manifest=d/'data_manifest.json'
        if not manifest.exists():continue
        if d.name in ('data_qwen_person_audit','data_qwen_balanced_people_all16_qualification'):
            paths=['data_manifest.json']+[str(p.relative_to(d)) for p in sorted(d.rglob('*.npz'))]
            if len(paths)==1:raise ValueError('Missing person intervention arrays')
        else:
            paths=['data_manifest.json','train.npz','train_key_edit.npz','val.npz','val_key_edit.npz','test.npz',
                   'test_key_edit.npz','test_matched_ctrl_orig.npz','test_matched_ctrl_edit.npz','test_plus256.npz']
        probes=[dict(path=k,expected='file') for k in paths]
        assets.append(dict(id='e04_'+d.name,category='dataset',title_cn=d.name,payload_status='PREPARED_DATA_PRESENT',
            locations=[dict(path=str(d),expected='directory',probes=probes)],manifest_sha256=sha(manifest)))
    if not assets:raise ValueError('No datasets found')
    verify_catalog('versioned_panels',assets)
def inventory():
    a=[];rows=[]
    def add(p,kind,key,expected=''):
        assert p.is_file(),str(p)
        digest=sha(p)
        if expected and digest!=expected:raise ValueError('Different payload: '+str(p))
        ident='e04_'+key
        a.append(dict(id=ident,category='checkpoint',title_cn=key,payload_status='MODEL_STATE_PRESENT',
                      locations=[dict(path=str(p),expected='file')],sha256=digest))
        rows.append(dict(id=ident,category=kind,path=str(p),bytes=p.stat().st_size,sha256=digest))
    for parent,n in [('micro',24),('micro_pilot',21)]:
        complete=list((OUT/parent).glob('*/complete.json'))
        if len(complete)!=n:raise ValueError((parent,len(complete),n))
        for f in sorted(complete):
            obj=load(f);add(f.with_name('model.pt'),parent,parent+'_'+f.parent.name,obj.get('checkpoint_sha256',obj.get('checkpoint','')))
    for f in sorted((OUT/'micro_gate_repair').glob('G*/complete.json')):
        obj=load(f);add(f.with_name('model.pt'),'micro_gate_repair','micro_gate_repair_'+f.parent.name,obj['weights_sha256'])
    panels=['qwen']
    if load(OUT/'qwen/person_audit/person_gate.json')['requires_clean_replication']:panels.append('qwen_balanced_people')
    for panel in panels:
        registered=load(OUT/panel/'qualified_courses.json')
        for seed,meta in registered['seeds'].items():
            add(Path(meta['path']),'qwen_course',f'{panel}_course_{seed}',meta['sha256'])
            fit=OUT/panel/f'fit_{seed}';cfg=load(fit/'config.json');sel=load(OUT/panel/'selection.json')['seeds'][seed]
            assert len(sel['checkpoints'])==10 and set(cfg['active'].values())=={155692}
            for step,digest in sorted(sel['checkpoints'].items(),key=lambda item:int(item[0])):
                fold=fit/f'step_{int(step):03}'
                add(fold/'adapters.pt','six_qwen_adapters',f'{panel}_experts_{seed}_{step}',digest)
                if not (fold/'optimizer_and_rng.pt').is_file():raise FileNotFoundError(fold/'optimizer_and_rng.pt')
    with (OUT/'checkpoint_inventory.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    verify_catalog('output_states',a)
def figure_checks():
    results={}
    for fig in FIGS:
        p=OUT/(fig+'.png');pdf=p.with_suffix('.pdf')
        assert pdf.read_bytes().startswith(b'%PDF-')
        with Image.open(p) as im:
            im.load();dpi=im.info.get('dpi',())
            assert len(dpi)==2 and min(dpi)>299 and min(im.size)>1060,(p,dpi,im.size)
            results[fig]=dict(pixels=list(im.size),dpi=list(dpi),png_sha256=sha(p),pdf_sha256=sha(pdf))
    dump(REC/'figure_checks.json',results)
def pack():
    figure_checks()
    required=('summary_e04_cn.md','cases_e04_cn.md','qwen_learning_curve_ci.csv','qwen_efficiency_ratios.csv',
              'qwen_threshold_costs.csv','qwen_endpoint_paired.csv','checkpoint_inventory.csv')
    for name in required:assert (OUT/name).is_file(),name
    files={p for p in OUT.iterdir() if p.is_file() and p.suffix in {'.md','.pdf','.png','.csv','.json'}}
    for k in ('micro/analysis','micro_pilot/analysis','micro_blind/analysis','qwen','independent_controls','independent_controls/bridge_probe'):
        files.update(p for p in (OUT/k).glob('*') if p.is_file() and p.suffix in {'.md','.csv','.json'})
    for d in RUN.glob('data_qwen*'):
        files.update(p for p in d.glob('*') if p.is_file() and p.suffix in {'.md','.csv','.json'} and not p.name.endswith('.partial'))
    files.update(p for p in (RUN/'data_micro_blind').glob('*') if p.suffix in {'.md','.json'})
    files.update(p for p in (OUT/'micro_blind').glob('*.json'))
    for root in (OUT/'qwen/person_audit',OUT/'qwen/balanced_transfer',OUT/'qwen_balanced_people',OUT/'micro_gate_repair'):
        if root.exists():
            files.update(p for p in root.rglob('*') if p.is_file() and p.suffix in {'.md','.csv','.json'})
    for d in ('micro','micro_pilot'):
        files.update((OUT/d).glob('*.md'))
        for f in ('config.json','complete.json','test_summary.csv','curves.csv','updates.csv','frozen_same_clause_value_patch.csv','long_distance_reader.csv','native_head_audit.csv'):
            files.update((OUT/d).glob('*/'+f))
    for leaf in ('result.json','config.json','calibration.json','timeline.json','counts_17.csv'):
        files.update((OUT/'qwen').glob('*/'+leaf))
    files.update(x for x in REC.iterdir() if x.suffix in ('.json','.csv','.md') and not x.name.startswith(('submit-','state-')) and x.is_file())
    files.discard(REC/'delivery.json')
    entries={p.resolve():str(p.relative_to(RUN)) for p in files}
    for p in [FORMAL/'protocol.md',FORMAL/'summary_cn.md',FORMAL/'detailed_cn.md',
              MAIN/'explore/1203_e04_efficiency/log.md',MAIN/'problem_anchors/03_spectral_attention_training/anchor_cn.md']:
        assert p.is_file(),p;entries[p.resolve()]='research/'+str(p.relative_to(MAIN))
    for p in list(CODE.glob('*.py'))+list(CODE.glob('*.sh')):entries[p.resolve()]='code/'+p.name
    reusable={'1201_spectral_training':['split_model.py','data_panel.py'],
              '1202_entity_routing':['qwen_train.py','qwen_experts.py','qwen_experiments.py','micro_model.py','micro_spectra.py','data_panel.py'],
              '1202_twohop_sae_routing':['dispatch.py']}
    for group,names in reusable.items():
        for name in names:
            p=CODE.parent/group/name
            if p.is_file():entries[p.resolve()]=f'reused_code/{group}/{name}'
    def portable(p,member):
        def sub(match):
            raw,mark,anchor=match.group(1).partition('#')
            if '://' in raw or not raw:return match.group(0)
            ref=(p.parent/raw).resolve()
            if ref not in entries:return match.group(0)
            return ']('+posixpath.relpath(entries[ref],posixpath.dirname(member) or '.')+mark+anchor+')'
        return re.sub(r'\]\(([^)\n]+)\)',sub,p.read_text())
    dest=Path('/mnt/data');dest.mkdir(exist_ok=True)
    package=OUT/'E04_results.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p,member in sorted(entries.items()):
            if p.suffix=='.md':z.writestr(member,portable(p,member))
            else:z.write(p,member)
        z.writestr('README.md','# E04 合成检索实验\n\n[四项判决与结果](results/summary_e04_cn.md) · [四道原题](results/cases_e04_cn.md) · [配对倍率](results/qwen_efficiency_ratios.csv) · [微型模型补齐实体绑定后的数据](results/micro_pilot/analysis/)\n')
    chosen=Path(load(OUT/'qwen/qualified_courses.json')['data_root'])
    ds=OUT/'E04_Qwen_panel.zip'
    with zipfile.ZipFile(ds,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        data_dirs=[chosen,RUN/'data_qwen_balanced_people',RUN/'data_qwen_person_audit',RUN/'data_qwen_balanced_people_all16_qualification']
        for data_dir in data_dirs:
            for p in sorted(data_dir.iterdir()):
                if p.is_file() and p.suffix in {'.md','.json','.jsonl','.csv','.npz'}:z.write(p,data_dir.name+'/'+p.name)
    for p in (package,ds):
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    exported=[package,ds,OUT/'summary_e04_cn.md',OUT/'cases_e04_cn.md',OUT/'cases_e04_predictions.csv']+[OUT/(f+ext) for f in FIGS for ext in ('.pdf','.png')]
    for p in exported:shutil.copyfile(p,dest/p.name)
    dump(REC/'delivery.json',{p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in exported})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--part',choices=['panels','assets','package'],required=True);option=ap.parse_args().part
    {'panels':panels,'assets':inventory,'package':pack}[option]()
