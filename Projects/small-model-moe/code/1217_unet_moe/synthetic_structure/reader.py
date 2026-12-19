"""Cache the outputs of the old U53 U-Net before it saw any mapping task."""
from sources import *
import time
import torch
from engine import build, fingerprint


def frozen(w):
    q = PROJECT/f'u53/train/{w}_H_02_u_fm'
    f = q/'step2016.pt'
    h = sha(f)
    m = read(PROJECT/'u53/manifest.json')
    assert h == m['files'][str(f.relative_to(PROJECT/'u53'))] == read(q/'checkpoints.json')[f.name]['sha']
    ck = torch.load(f,map_location='cpu',weights_only=False)
    c = ck['config']
    assert ck['step']==2016 and ck['tokens']==129024
    assert c['arch']['query_paths']=='fm' and c['data']==f'inputs/balanced{w}'
    assert c['asset_hash']==sha(PROJECT/c['data']/'manifest.json')
    model = build(c['arch'])
    model.load_state_dict(ck['model'],strict=True)
    return model.cuda().eval().requires_grad_(False),q,h


@torch.no_grad()
def decode(model, prefix):
    rows, output = [], []
    for sub in torch.from_numpy(prefix).long().cuda().split(256):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(sub,last=True,trace=True)
            # This vector, not a gold colour, was sent to the LM head.
            z = model.final_norm(result['attention'][:,-1]+result['delta'][:,-1])
            assert torch.equal(model.lm_head(z),result['logits'])
            rows.append(z.float().cpu())
            output.append(result['logits'].argmax(-1).cpu())
    return torch.cat(rows).numpy(),torch.cat(output).numpy()


def create():
    rel = 'inputs/ss_reader'
    dest = ROOT/rel
    dest.mkdir(parents=True)
    strict(source_ids(),dest/'source_access.json')
    footprint = []
    for w in SOURCE:
        model, home, checksum = frozen(w)
        p = PROJECT/f'inputs/balanced{w}'
        check_files(p,read(p/'manifest.json')['files'])
        with np.load(p/'arrays.npz') as data:
            a,b = data['pre_x'],data['old_x']
            raw,held = data['pre_y'].astype('i8'),data['old_raw'].astype('i8')
            assert a.shape==(64512,45) and b.shape==(2048,45)
            assert np.array_equal(data['old_y'],held)
            assert np.unique(np.r_[a[:,43],b[:,43]]).size==1
            # E15 uses four rows of two-key references and independently shuffled query aliases.
            def docs(x):
                f=x.astype('i8')
                codes=np.sort((f[:,2:33:8]*71+f[:,4:33:8])*71+f[:,7:32:8],axis=1)
                return set(codes.view(np.dtype('V32')).ravel().tolist())
            assert docs(a).isdisjoint(docs(b))
        z, pred = decode(model, a)
        ev, pred_ev = decode(model,b)
        ground = raw-55
        truth = held-55
        assert ground.min()==truth.min()==0 and ground.max()==truth.max()==15
        assert np.isfinite(z).all() and np.isfinite(ev).all()
        assert (truth[::2]!=truth[1::2]).all()
        summary=dict(world=w, checkpoint=str(home/'step2016.pt'), sha=checksum,
                    fingerprint=fingerprint(model), parameters=sum(q.numel() for q in model.parameters()),
                    train_hash=digest(a,raw), eval_hash=digest(b,held),
                    correct_train=int((raw==pred).sum()),correct_test=int((held==pred_ev).sum()),
                    train=len(a), eval=len(b), raw_count=np.bincount(ground).tolist(),
                    test_count=np.bincount(truth).tolist())
        print('reader',w,summary['correct_train'],summary['correct_test'],summary['test_count'],flush=True)
        assert summary['correct_test'] >= .97*len(b)
        np.savez(dest/f'w{w}.npz', train=z, test=ev, raw=ground, held=truth)
        footprint.append(summary)
        del model
    for file in ['reader.py','sources.py']:
        import shutil
        shutil.copyfile(HERE/file,dest/file)
    seal(dest, dict(id='um1217_inputs_ss_reader', parents=source_ids(), records=footprint,
                    features='final_norm of frozen fm U53 at step 2016 on nominal E15 lookup',
                    torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                    version={name:sha(BASE/name) for name in ['cross.py','pyramid.py','engine.py']}))
    register(rel)


if __name__=='__main__':
    torch.set_num_threads(1)
    create()

