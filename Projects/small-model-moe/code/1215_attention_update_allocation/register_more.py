"""Register frozen diagnostics, CPU calibration states and technical partials, distinct from complete cells."""
from register import add,ROOT
from pathlib import Path
import sys
def part(tag,title,src,paths,ids,descr,jobs,analysis=False):
    key=f'{"analysis" if analysis else "ckpt"}_a12_{tag}_20261215'
    if (ROOT/'registry'/f'{key}.json').exists():
        print('already indexed',key);return
    assert paths
    assert all((ROOT/k).is_file()for k in src)
    add(key,title,paths,ids,descr,'conditional_attention_readout'if analysis else'attention_checkpoint',
        jobs,'analysis'if analysis else'checkpoint',src)
if __name__=='__main__':
    key=sys.argv[1]
    if key=='partial':
        base=ROOT/'large-r6'
        assert len(list(base.glob('stream[0-3]/*/result.json')))==75+4*9
        missing=[t for t in base.glob('stream[0-3]/*/final.pt') if not (t.parent/'result.json').is_file()]
        assert len(missing)==1 and missing[0].parent.name.startswith('mulCal')
        allp=set(base.rglob('*.pt'))
        for t in missing:allp.remove(t)
        args=['registered/extra-r6/code.sha256']
        ids=['model_qwen3_0p6b_base_official_a5','analysis_a12_attention_qwen_20261215','ckpt_a12_largedev_20261215']
        part('large75','A12 Qwen3 第 19 层原有 75 个完整确认终点及技术检查',args,sorted(allp),ids,
            '75 completed full-grid endpoints on Qwen3 L19 v_proj and o_proj increments, plus direction and smoke states. Omit the separate interrupted cell. Combine with repair manifest only.',['pt-sydfw86c'])
        part('interrupted','A12 首次前缀通道验证未完成，仅作证据',args,missing,ids,
            'Failed strict nonzero check on the sparse post-training evaluation. Never eligible for scoring. Compare token differences against retry.',['pt-sydfw86c'])
    elif key=='repair':
        p=ROOT/'repair-r8'
        assert (p/'DONE').exists()
        a=[f for f in p.rglob('final.pt') if not f.parent.is_symlink()]
        assert len(a)==9
        part('repair','A12 真实 NTP 第 1 流补齐的九个分支',['registered/finish-r8/code.sha256'],a,
            ['ckpt_a12_large75_20261215','model_qwen3_0p6b_base_official_a5'],
            'Nine recomputed or missing endpoints. The reconstructed readout references 75 valid cells by immutable symlink. No duplicated scoring.',[sys.argv[2]])
    elif key=='fold':
        td=sys.argv[2]
        p=ROOT/'bypass-c1'/td
        assert (p/'DONE').exists()
        ids={'s2':'newtest','s3':'modtest','s5':'syntax'}
        refs=['ckpt_a12_'+ids[td]+'_20261215']
        part('fit'+td,'A12 合成语料折叠与条件补写校准 '+td,['registered/bypass-c1/code.sha256'],list(p.rglob('calibration.pt')),refs,
            'Frozen merged corrections and fitted scores only. Original ordinary V or O endpoint required. Diagnostic on synthetic language. No model training.',[])
    elif key=='serve':
        p=ROOT/'serve-r8'
        assert (p/'DONE').exists()
        part('serve','A12 网页 NTP 公共修正及评分头',['registered/finish-r8/code.sha256'],list(p.glob('stream*/*_coeff.pt')),
            ['ckpt_a12_repair_20261215','ckpt_a12_large75_20261215','model_qwen3_0p6b_base_official_a5'],
            'Coefficient states of eight Qwen3-0.6B L19 O or V ordinary Top-2 branches. Need native checkpoint and trained parent. Frozen calibration. No new model training.',[sys.argv[2]])
