from pathlib import Path
import json,os
L=Path(os.environ['WL']);root=Path(os.environ['WO']).parent
a=json.load(open(L.parent/'1222_stage_write/assets.json'))
li=a['assets']=[v for v in a['assets'] if v['id'] in ('hrj_gpt2_tokenizer_1219','h16_dclm_269','h16_dclm_268','h16_dclm_278','read8_v7_base_061036')]
def add(tag,path,w=False,**kwargs):
    assert path.is_file()
    li.append(dict(id=tag,title_cn=tag,category='model_checkpoint' if w else 'dataset',payload_status='MODEL_STATE_PRESENT' if w else 'SOURCE_FILES_PRESENT',identity=kwargs,locations=[dict(path=str(path),expected='file')]))
for arm,p in [('base','1220_pair/d384'),('l5','1222_write_train'),('l8','1222_write_train'),('full','1222_v7full')]:
    for step in ([500,1000] if arm=='full' else [500,1000,3000,6000]):
        add(f'wm_{arm}_{step}',root/p/('run_'+arm)/f'weights_{step:06}.pt',True,arm=arm,step=step)
    add('wm_src_'+arm,root/p/'src/v7_arch.py')
for tag in ['pilot','main']:add('h19_'+tag,root/'1222_stage_write'/(tag+'.npz'))
(L/'assets.json').write_text(json.dumps(a,ensure_ascii=False,indent=2))
