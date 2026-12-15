"""Register only archived state files after the whole stage completes, or explicitly flagged debug runs."""
from register import add,ROOT
import sys,json
from pathlib import Path
def register(stage,desc,dirs,snap,job,real=False,cpu=False,diagnostic=False):
    members=[]
    for name in dirs:
        fold=ROOT/name
        assert fold.is_dir() and ((fold/'DONE').exists() or cpu or diagnostic)
        members.extend(fold.rglob('*.pt'))
    keys=(['model_qwen3_0p6b_base_official_a5','analysis_a12_attention_qwen_20261215'] if real else [])
    key=f'ckpt_a12_{stage}_20261215'
    if (ROOT/'registry'/f'{key}.json').exists():raise ValueError('duplicate '+key)
    if real:
        note='Increment on Qwen3-0.6B-Base zero-based L19 o_proj only. Requires the identical base and tokenizer. Training samples are disjoint DCLM prefixes, short NTP runs.'
        if stage.startswith('large'):note=note.replace('o_proj only','one of o_proj or v_proj')
    else:
        note='Synthetic word-level NTP. Use the saved world seed and manifest, exact vocabulary and configuration in named snapshot. Includes starting states, per-arm terminal state, technical smoke and basis where applicable.'
    if cpu or diagnostic:note='Diagnostic only. Includes partial/failed checks if present. No scored experiment. '+note
    note+=' Directories '+', '.join(dirs)
    add(key,desc,members,keys,note,'qwen_attention_increments' if real else 'synthetic_attention_model',job,'checkpoint',snap)
if __name__=='__main__':
    if sys.argv[1]=='early':
        a=['registered/wave-r2/code.sha256']
        b=['registered/natural-r3/code.sha256']
        register('cpu_syn','A12 合成工程检查与独立开发，含未入表诊断', ['cpu_sanity1','cpu_dry11029','cpu_novel2'],a+b,[],cpu=True)
        register('cpu_ntp','A12 Qwen3 断点恢复检查与初次失败状态',['cpu_n1','cpu_n2'],b,[],real=True,cpu=True)
        for x,k in [('syndev','开发'),('syn','确认')]:
            register(x,'A12 合成第一轮'+k+'及同阶段资格检查',[x+'-r2'],a,['pt-0irk1pu2'])
    else:
        stage,desc,folder,snap,job,kind=sys.argv[1:7]
        register(stage,desc,folder.split(','),['registered/'+snap+'/code.sha256'],[job],real='real'in kind,cpu='cpu'in kind,diagnostic='failed'in kind)
