"""Read-only per-run acceptance for the SS3 development heads; no model selection."""
import argparse
import shutil

import pandas as pd
import torch
from ss3_tasks import *


def one(root,record,v):
    w = record['w']
    d = root/'train'/record['name']
    ck = torch.load(d/'final.pt',map_location='cpu',weights_only=False)
    info = read(d/'metrics.json')
    assert info['sha']==record['sha']==sha(d/'final.pt')
    cfg = ck['config']
    assert ck['step']==END and ck['tokens']==END*BATCH
    assert cfg['seed']==100000+record['family']
    assert ck['step']==ck['data_cursor'] and cfg==read(d/'config.json')
    assert info['start']==ck['start']
    assert cfg['parent']==sha(ROOT/'inputs'/cfg['data']/'manifest.json')
    assert read(d/'events.json')['last_token']==ck['tokens']
    assert set(ck['outputs'])==set(GRID.values())
    with np.load(d/'updates.npz') as updates:
        history = updates['rows']
        assert np.array_equal(history,ck['history']) and np.isfinite(history).all()
        assert (updates['counts']==BATCH).all()
        assert updates['rare'].sum()==16*192
        assert np.allclose(updates['lr'],np.minimum(np.arange(1,END+1)/8,1.)*cfg['train']['lr'])
        np.testing.assert_allclose(history[:,0]+cfg['balance']*history[:,1],history[:,3],atol=2e-6)
    cell = record['cell']
    plan,x = v['test_plan'],v['test_raw']
    raw = v[cell][plan,x]
    old = plan<4
    target = (~old)&v['target'][plan-4]
    seen = v['allowed'][plan-4,x]
    z = raw.copy()
    z[~old] = v['bases'][v['p'][plan[~old]-4],x[~old]]
    changed = raw!=z
    assert np.array_equal(changed,v['role_'+cell][plan,x])
    groups = {'old':old,'seen':seen&~old,'zero':~seen&~old,
              'target_seen':target&seen,'target_zero':target&~seen,
              'target_seen_modify':target&seen&changed,'target_zero_modify':target&~seen&changed,
              'target_zero_base':target&~seen&~changed}
    assert groups['target_zero'].sum()==512 and groups['target_seen'].sum()==1536
    base = dict(tag=root.name,world=w,family=record['family'],sibling=record['sibling'],cell=cell,
                mode=record['mode'],lr=cfg['train']['lr'],seed=cfg['seed'])
    measured = dict(**base,sha=record['sha'],start=info['start'],warm_hash=digest(history[:WARM]),
                    steps=END,tokens=ck['tokens'],updates_seconds=info['updates'],all_seconds=info['wall'],
                    scored_answers_per_second=ck['tokens']/info['updates'],
                    answers_per_wall_second=ck['tokens']/info['wall'],peak_allocated=info['peak'],
                    params=info['budget']['total'],linear_macs=info['budget']['linear_mac_executed'],
                    warm=info['eval']['old']['old'],warm_eligible=info['eval']['old']['old']>=.95)
    observations = []
    captures = ck['outputs']
    for step,stage in GRID.items():
        item = captures[stage]
        summary = info['eval'][stage]
        assert np.isfinite(item['nll']).all() and np.isfinite(item['confidence']).all()
        if record['mode'] in ('serial_cap','parallel_prob'):
            assert {'hard_pred','coarse_pred','hard_coarse_pred','direct','soft_routes'}<=item.keys()
            assert np.isfinite(item['direct']).all()
        for kind in ['','hard_','coarse_','hard_coarse_']:
            if kind+'pred' not in item:continue
            y = z if 'coarse' in kind else raw
            pred = item[kind+'pred']
            nll = item[kind+'nll']
            assert len(pred)==len(nll)==len(raw) and pred.max()<16
            assert np.isfinite(nll).all() and nll.min()>=0
            right = pred==y
            was = captures['old'][kind+'pred']==y
            new = captures['x16'][kind+'pred']==y
            out = dict(**base,kind=kind.rstrip('_') or 'main',stage=stage,step=step,targets=step*BATCH)
            for g,ix in groups.items():
                denom = int(ix.sum())
                num = int((right&ix).sum())
                out[g+'_n'] = denom
                out[g+'_correct'] = num
                out[g+'_nll_sum'] = float(nll[ix].astype('f8').sum())
                if not kind:
                    assert summary[g+'_n']==denom and summary[g+'_correct']==num
                    if denom:
                        assert abs(summary[g]-num/denom)<1.e-9
                        assert abs(summary[g+'_nll']-out[g+'_nll_sum']/denom)<1.e-5
                if g=='old' or (stage=='review' and g in ('seen','zero','target_seen','target_zero','target_zero_modify')):
                    origin = was if g=='old' else new
                    out[g+'_was_right'] = int((ix&origin).sum())
                    out[g+'_lost'] = int((ix&origin&~right).sum())
                    if not kind:
                        assert out[g+'_lost']==summary[g+'_lost']
                        assert out[g+'_was_right']==summary[g+'_was_right']
            observations.append(out)
    return measured,observations


def main(tags,name):
    torch.set_num_threads(1)
    dst = ROOT/'analysis'/name
    dst.mkdir(parents=True)
    strict(['um1217_'+t for t in tags],dst/'access.json')
    raw,obs = [],[]
    metadata = {}
    data = verify('inputs/ss_d3')
    for tag in tags:
        r = ROOT/tag
        m = read(r/'manifest.json')
        entry = read(REPO/'assets/catalog.json')['assets']
        saved, = [q for q in entry if q['id']=='um1217_'+tag]
        assert saved['identity']['sha256']==sha(r/'manifest.json')
        assert m['families']==[36001,36002] and m['kind']==KIND
        for item in data['records']:
            w = item['w']
            with np.load(ROOT/'inputs/ss_d3'/f'w{w}.npz') as f:
                v = {k:f[k] for k in f.files}
            for q in m['records']:
                if q['w']!=w:continue
                assert q['sha']==m['files']['train/'+q['name']+'/final.pt']
                row,scores = one(r,q,v)
                raw.append(row)
                obs.extend(scores)
        metadata[tag]=dict(sha=sha(r/'manifest.json'),runs=len(m['records']),
                           config_to_manifest_seconds=(r/'manifest.json').stat().st_mtime-(r/'config.json').stat().st_mtime)
        print('audit passed',tag,len(m['records']),flush=True)
    arms = pd.DataFrame(raw)
    assert (arms.groupby('family').start.nunique()==1).all()
    with_n = arms.assign(N=arms.cell.str[-1])
    assert (with_n.groupby(['tag','family','N','mode']).warm_hash.nunique()==1).all()
    arms.to_csv(dst/'runs.csv',index=False)
    pd.DataFrame(obs).to_csv(dst/'counts.csv',index=False)
    arms.groupby(['tag','mode'])[['updates_seconds','all_seconds','scored_answers_per_second','peak_allocated','warm','warm_eligible']].mean().to_csv(dst/'timing.csv')
    shutil.copyfile(HERE/'ss3_checks.py',dst/'ss3_checks.py')
    seal(dst,dict(metadata=metadata,updates='training blocks with warmup and CUDA Graph capture, excludes evaluations',
                  wall='per branch including evaluation, log validation and checkpoint',
                  throughput='single scored answers per second, excludes precomputed reader'))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('tags',nargs='+')
    args=a.parse_args()
    main(args.tags,args.name)

