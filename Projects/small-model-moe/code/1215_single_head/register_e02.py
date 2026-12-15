"""Register actual member hashes after verifying the mounted payloads."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'1215_attention_update_allocation'))
import register

root=Path('/data/250010109/MoE_Router/experiments/1215_single_head')
register.ROOT=root
register.E01='research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/protocol.md'
if __name__=='__main__':
    attempt,job=sys.argv[1:]
    run=root/attempt
    assert (run/'DONE').is_file()
    audit=json.loads((root/('checked-'+attempt+'.json')).read_text())
    if 'states' in audit:
        for m in audit['states']:
            assert register.sha(run/m['path'])==m['sha256']
        ref=[str(root/'registered'/attempt/'code.sha256'),str(root/'registered/dev_extension.sha256'),
             str(root/'inputs/resume.sha256')]
        register.add(f'ckpt_e02_onehead_smoke_20261215_{attempt}','单头 Attention 补充开发工程检查',
                     list((run/'smoke').rglob('*.pt')),[], 'Engineering checks only. Four-step warmup and two-step branch smoke.',
                     'synthetic_attention_model',[job],'checkpoint',ref)
        register.add(f'ckpt_e02_onehead_paired_20261215_{attempt}','单头 QKVO 开发世界的两种起点和完整增量',
                     [run/m['path'] for m in audit['states']],['ckpt_e02_onehead_dev_20261215_r1'],
                     'Exploratory DEV. Use one 96-wide head per layer. Early requires the seed-matched r1 Dense mix0.001. Long uses seed-matched long/mix0.001. Use stored lookup and positions of the projection. No confirm worlds.',
                     'synthetic_attention_model',[job],'checkpoint',ref)
        sys.exit(0)
    for m in audit['models']:
        assert register.sha(run/m['path'])==m['sha256']
    source=[str(root/'registered'/attempt/'code.sha256'),str(root/'registered/approval.sha256')]
    work=[('smoke','检查','local CPU and on-pod smoke only',
            [*list((root/'engineering2').rglob('*.pt')),*list((run/'smoke').rglob('*.pt'))])]
    for part,cn,idx in [('dev','开发','202612150'),('confirm','独立复核','202612155')]:
        members=[run/m['path'] for m in audit['models'] if m['path'].startswith(idx)]
        if members:
            work.append((part,cn,'Dense warm and mixed states plus full matrix increments. Load D and lookup on the same seed mixture chosen in mix.json. No external parent. Per-world warm/manifest.json specifies word IDs, rule table and stream.',members))
    for part,cn,note,members in work:
        key=f'ckpt_e02_onehead_{part}_20261215_{attempt}'
        register.add(key,'单头 Attention 的 QKVO 完整更新与梯度分解 · '+cn,members,[],
                     'E02 two layers, HEADS=1, synthetic causal NTP. '+note,
                     'synthetic_attention_model',[job],'checkpoint',source)
