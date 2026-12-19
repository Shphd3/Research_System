"""Independent, paired single-card jobs in one reservation, gated on all four smoke tests."""
from util import *
import subprocess,sys

def launch(stage):
    out=Path(os.environ['OUT'])
    spec=json.loads(Path(stage+'.json').read_text())
    queues=spec['queues']
    assert len(queues)==int(os.environ.get('EXPERIMENT_GPUS','4')) and all(queues)
    name=spec.get('data','text')
    for mode in ['smoke','train']:
        if mode=='train' and spec.get('finish_r15'):
            from recover15 import restore_missing
            restore_missing()
        dest=out/mode
        dest.mkdir()
        workers=[]
        for gpu,arms in enumerate(queues):
            command=[sys.executable,'-u','train.py',name,str(dest),'--batch',str(spec['batch']),'--arms',*arms,'--seeds']
            command+=[str(v) for v in (spec['seeds'][:1] if mode=='smoke' else spec['seeds'])]
            if mode=='smoke':command+=['--smoke']
            if spec.get('stats'):command+=['--stats']
            for k in ['dim','layers','heads','rank','lr','dev','rows','epochs']:
                if k in spec and not (mode=='smoke' and k=='epochs'):command+=['--'+k,str(spec[k])]
            print(gpu,command,flush=True)
            with (dest/f'gpu{gpu}.log').open('x') as log:
                workers.append(subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,GPU_ID=str(gpu))))
        codes=[p.wait() for p in workers]
        assert not any(codes),codes
        details=[json.loads(p.read_text()) for p in sorted(dest.glob('s*/metrics.json'))]
        assert len(details)==sum(map(len,queues))*(1 if mode=='smoke' else len(spec['seeds']))
        for seed in set(v['seed'] for v in details):
            same=[v for v in details if v['seed']==seed]
            from paired_width import original_hashes,is_control
            original_hashes(same)
            for k in ('stream_sha256','budget','updates'):
                assert len({x[k] for x in same})==1,(k,seed)
            assert all(v['checkpoint']['tokens']==v['budget']==v['tensorboard']['last_token'] for v in same)
            seen={}
            for row in same:
                if 'head_sha256' in row:
                    arm=row['model']['arm']
                    model=arm.split('_',3)[-1] if arm.startswith('risk_') else arm
                    if model.startswith('spectrum_'):
                        from gradient_spectrum import parse as read_spectrum
                        model=read_spectrum(model)['base']
                    if model.startswith('matchup_'):
                        from align_loss import parse as read_alignment
                        model=read_alignment(model)['arm']
                    if model.startswith('coach_'):
                        from coach import parse
                        model=parse(model)['arm']
                    family='aligned' if model.startswith('aligned_') else 'direct'
                    if model.startswith('aligned_'):
                        key=('aligned_experts',is_control(arm))
                        assert seen.setdefault(key,row['expert_sha256'])==row['expert_sha256'],(seed,arm)
                        model=model.removeprefix('aligned_')
                    head=model.split('_',6 if model.startswith('grouped_') else 4)[-1]
                    assert seen.setdefault(('head',head),row['head_sha256'])==row['head_sha256'],(seed,arm)
                    assert seen.setdefault(('extra',family,head),row['expert_sha256'])==row['expert_sha256'],(seed,arm)
                    if model.startswith('grouped_'):
                        group,_,feature=model.split('_',4)[1:4]
                        label=(family if family=='aligned' else 'direct_'+head,group,feature)
                        assert seen.setdefault(label,row['router_start_sha256'])==row['router_start_sha256'],(seed,arm)
            if mode=='smoke':assert all(v['smoke']['max_diff']<1e-5 for v in same)
        save(out/(mode+'_checked.json'),details)
        print('passed',mode,len(details),flush=True)
    if spec.get('post'):
        for argv in spec['post']:
            subprocess.run([sys.executable,'-u',*argv],check=True)
if __name__=='__main__':launch(sys.argv[1])
