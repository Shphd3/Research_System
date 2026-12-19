"""Content-addressed views. Keep the original arrays, tokenizer, plan order and split."""
from universal import *
from registry import register

def view(key):
    assert key in ('dclm','wiki')
    rel='inputs/'+key
    p=ROOT/rel
    d=ROOT.parent/'1216_causal_experts'/('text' if key=='dclm' else 'corpus_wikimix')
    meta=read(d/'manifest.json')
    assert meta['kind']=='text' and meta['vocab']==8192 and meta['span']==256
    files=['train.npy','dev.npy','eval.npy','groups.npy','counts.npy','tokenizer.json']
    if key=='wiki':files+=['plans.npy','assignments.json','case_counts.npy','bank_index.npy','dev_index.npy','eval_index.npy']
    else:files+=['train_index.npy','dev_index.npy','eval_index.npy']
    source='ce1216_'+d.name
    checks={k:meta['files'][k] for k in files}
    check_files(d,checks)
    if not (p/'manifest.json').exists():
        p.mkdir(exist_ok=True)
        for k in files:
            f=p/k
            if not f.is_symlink():f.symlink_to(d/k)
            assert f.resolve()==(d/k).resolve()
        save(p/'source.json',dict(root=str(d),manifest=sha(d/'manifest.json'),adapter=sha(Path(__file__))))
        seal(p,dict(kind='natural',id=registry_id(rel),source=source,
                    **{k:meta[k] for k in ('vocab','train','span','dev','eval')}))
    assert all(read(p/'manifest.json')['files'][k]==checks[k] for k in checks)
    register(rel)

if __name__=='__main__':
    for name in sys.argv[1:]:view(name)

