"""Export one inference-only snapshot. Model and tokenizer are self-contained after unzipping."""
from util import *
import torch,zipfile,sys
from next_token import read,forecast

def export(stage,seed,arm,out):
    root=ROOT/'remote'/stage
    train=root/'results/train'
    key=f's{seed}_{arm}'
    p=train/key
    spec=json.load(open(p/'metrics.json'))
    digest=sha(p/'final.pt')
    assert digest==spec['checkpoint']['sha256']==json.load(open(train/'manifest.json'))['files'][key+'/final.pt']
    cfg=json.load(open(root/'release'/(stage+'.json')))
    data=ROOT/cfg.get('data','text')
    assert spec['budget']==cfg['rows']*spec['model']['span']*cfg.get('epochs',1)
    cp=torch.load(p/'final.pt',weights_only=False,map_location='cpu')
    assert cp['tokens']==spec['budget']
    assert cp['config']['dataset_sha256']==sha(data/'manifest.json')
    architecture=spec['model'].copy()
    assert architecture['arm']==arm
    if arm.startswith('risk_'):
        from risk import parse
        architecture['arm']=parse(arm)[2]
    if architecture['arm'].startswith('coach_'):
        from coach import parse as decode_guide
        architecture['arm']=decode_guide(architecture['arm'])['arm']
    head=architecture['arm'].removeprefix('aligned_')
    grouped=head.startswith('grouped_')
    fair=head.startswith('fair_top_plain_') or grouped
    if grouped:
        _,groups,style,feature,balance,weight,head=head.split('_',6)
        assert feature=='plain' and style in ('top','parallel','pair','pooled','coarse','global')
    elif fair:head=head.split('_',4)[-1]
    hybrid=head.startswith('hybrid_')
    study=head.startswith('study_')
    operator=head.startswith('operator_')
    feature_head=head.startswith('feature_')
    assoc=head.startswith('assoc_')
    assert head in ['dense','gridpast','gridpast1','one'] or hybrid or study or operator or feature_head or assoc
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    files=['model.py','expert.py']
    if hybrid:files+=['hybrid.py']
    if study or feature_head or assoc:files+=['study.py']
    if assoc:files+=['associative.py']
    if feature_head:files+=['feature_memory.py']
    if operator:files+=['operator_memory.py','queries.py','salient.py']
    if fair:files+=['fair_layers.py']
    if grouped:files+=['grouped_layers.py']
    for name in files:
        frozen=sha(root/'release'/name)
        # Earlier signed-off releases predate optional routing hooks. Export their exact source.
        accepted={
            'operator_memory.py':{'ea71f887561923da74fb4808bd4898a77f1946e0ad15420f239ee9495bc919d6'},
            'associative.py':{'479552e1c428370e9e414c991e1409242b70247ebc8f98d5fd3a7fa51f919586',
                              '76d02107f3c0f71e152cd4eedde8ff346b4887d75fc75fb2a2aecd8cf0b32197'},
        }
        assert frozen==sha(HERE/name) or frozen in accepted.get(name,set())
        shutil.copy(root/'release'/name,out/name)
        assert sha(out/name)==frozen
    for name in ['stream.py','next_token.py']:shutil.copy(HERE/name,out/name)
    if fair:
        for f in ('sparse_dispatch.py','ffn_probe.py'):shutil.copy(HERE/f,out)
    shutil.copy(data/'tokenizer.json',out/'tokenizer.json')
    assert torch.equal(cp['model']['tok_emb.weight'],cp['model']['lm_head.weight'])
    np.savez(out/'weights.npz',**{k:v.cpu().numpy() for k,v in cp['model'].items() if k!='lm_head.weight'})
    save(out/'forecast.json',dict(arch=architecture,train_arm=arm,seed=seed,stage=stage,targets=cp['tokens'],
         params=spec['params'],hashes={p.name:sha(p) for p in out.iterdir()},checkpoint=digest))
    guide=(HERE/'prediction_guide.md').read_text()
    if assoc:
        guide=guide.split('`arch.arm` 为')[0].rstrip()+'\n\n'+(HERE/'assoc_guide.md').read_text()
        shutil.copy(HERE/'assoc_probe.py',out)
    if feature_head:
        assert head.endswith('both_top32_256_128_gridpast1')
        guide=guide.split('`arch.arm` 为')[0].rstrip()+'\n\n'+(HERE/'feature_guide.md').read_text()
        for f in ('feature_probe.py','feature_margin.py'):shutil.copy(HERE/f,out)
    if operator:
        guide=guide.split('`arch.arm` 为')[0].rstrip()+'\n\n'+(HERE/'operator_guide.md').read_text()
        shutil.copy(HERE/'route_probe.py',out)
    guide=guide.replace('约 5265 万个',f"{cp['tokens']:,} 个")
    if head=='dense':
        guide=guide.split('每次输出含以下各项')[0].split('python next_token.py')[0]+'python next_token.py "The rainy season starts in the" --top 5 --sparse\n```\n\n这是仅使用词表预测的版本。gate 固定为 1，address 固定为 0。\n'
    if fair:
        shape=(f'每层将专家分作 {groups} 组，选法为 {style}，总共激活 {2*int(groups)} 个小专家。'
            if grouped else '每层使用 4 选 2 的标准专家。')
        guide+='\n偶数层为稀疏 FFN。'+shape+'加 `--sparse` 只计算选中的行。实际速度随设备、批量和前缀长度而变。\n'
        guide+='\n将第一句话最后一层、最后一个位置的 FFN 选择和比例换成第二句话的。词和专家的输入都保留第一句的。参数 `--group 0` 只换第 0 组，删除它可换全部。\n\n```bash\npython ffn_probe.py "They played music in the" "They planted trees in the"'+(' --group 0' if grouped else '')+'\n```\n\n输出的 actual 和 borrowed 是原预测与借用后预测。changed_pairs 统计入选集合变了几组，权重变化可另查 routes。不同长度或不同末词的句子不能直接用于排除位置和词形影响。\n'
    (out/'README.md').write_text(guide)
    torch.set_num_threads(1)
    model,tok,_=read(out,'cpu')
    assert all(torch.equal(v,cp['model'][k]) for k,v in model.state_dict().items())
    sample='The package was shipped to Wellington. The shipping address was listed as'
    checks=[]
    for mode in ['raw','fixed','public']+(['no_edit'] if (hybrid or study or operator or feature_head or assoc) else []):
        a=forecast(model,tok,sample,steps=6,top=5,mode=mode,cached=False)
        b=forecast(model,tok,sample,steps=6,top=5,mode=mode,cached=True)
        assert a['greedy_completion']==b['greedy_completion']
        delta=0.
        for s,t in zip(a['steps'],b['steps']):
            for x,y in zip(s['next'],t['next']):
                assert x['id']==y['id']
                delta=max(delta,abs(x['p']-y['p']))
        assert delta<1.e-4
        checks.append(dict(mode=mode,max_difference=delta,answer=b))
    if feature_head:
        from feature_probe import compare
        probe=compare(model,tok,'They played music in the','They planted trees in the')
        assert compare(model,tok,sample,sample)['tv']['both']<1.e-6
        save(out/'feature_example.json',probe)
    if assoc:
        from assoc_probe import compare
        demo=compare(model,tok,'They played music in the','They planted trees in the')
        assert compare(model,tok,sample,sample)['total_variation']==0.
        save(out/'assoc_example.json',demo)
    if fair:
        from ffn_probe import probe
        from sparse_dispatch import enable_sparse
        donor='An important document in transit. The address will be read as'
        assert probe(model,tok,sample,sample)['total_variation']==0
        save(out/'transfer_example.json',probe(model,tok,sample,donor))
        enable_sparse(model)
        a=checks[0]['answer']
        b=forecast(model,tok,sample,steps=6,top=5,mode='raw',cached=True)
        assert b['greedy_completion']==a['greedy_completion']
        gap=0.
        for s,t in zip(a['steps'],b['steps']):
            for x,y in zip(s['next'],t['next']):
                assert x['id']==y['id']
                gap=max(gap,abs(x['p']-y['p']))
        assert gap<1.e-4
        checks.append(dict(mode='raw_sparse_cached',max_difference=gap,answer=b))
    save(out/'test_output.json',checks)
    lines=[sha(p)+'  '+p.name for p in sorted(out.glob('*')) if p.is_file()]
    (out/'SHA256SUMS').write_text('\n'.join(lines)+'\n')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(out.glob('*')):
            if f.is_file():z.write(f,out.name+'/'+f.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(s)).hexdigest()==sha(archive.parent/s) for s in z.namelist())
    print(archive,sha(archive),[r['max_difference'] for r in checks])

if __name__=='__main__':export(sys.argv[1],int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))

