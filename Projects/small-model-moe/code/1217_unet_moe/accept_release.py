"""Auditable receipts for the frozen expert probes and the large A0 trajectory."""
from universal import *
import subprocess

def certificate(tag):
    base=ROOT/'remote'/tag
    rec=base/'acp_receipts'
    ver=base/'release'
    run=base/'results'
    submit,=rec.glob('submit-*.json')
    state=read(sorted((rec/'states').glob('*.json'))[-1])
    inputs=(ver/'inputs.txt').read_text().splitlines()
    assert state['name'] in read(submit)['raw_output'] and state['state']=='SUCCEEDED'
    assert (run/'DONE').is_file() and not (run/'FAILED').exists()
    subprocess.run(['sha256sum','--check','--quiet','code.sha256'],cwd=ver,check=True)
    hfiles=[ver/'code.sha256',ver/'data.sha256',ver/'local_checked.json',ver/'active.json',run/'checked.json',
            run/'engineering_checked.json',run/'train_checked.json',run/'devices.csv',submit]
    if (run/'verified.json').exists():
        hfiles=[p for p in hfiles if not p.name.endswith('_checked.json') or p.name=='local_checked.json']
        hfiles.append(run/'verified.json')
    if (ver/'native.txt').exists():
        subprocess.run(['sha256sum','--check','--quiet','native.txt'],cwd=ver,check=True)
        hfiles.append(ver/'native.txt')
    plan=next(x for x in (ver/'plan.txt').read_text().splitlines() if x.startswith('set -euo'))
    spec=read(ver/(tag+'.json'))
    profile=(ver/'profile.txt').read_text().strip()
    gpus=(run/'devices.csv').read_text().splitlines()[1:]
    probe=spec['offline'] in ('route_sae','boundary')
    frozen=spec['offline']=='boundary'
    assert profile==('5090-2-spot' if probe else '5090-4-reserved')
    assert len(gpus)==(2 if probe else 4) and all('5090' in x for x in gpus)
    if frozen:
        details=dict(task='frozen router pair intervention',objective='DEV ridge fit only. No training or optimizer.',
            inputs='prior SAE fits frozen, new DEV selects the margin cutoff and estimates the loss difference, disjoint EVAL',
            logging='measure/<checkpoint>/{check.json,observed.npz,sXX/routes.npz}, no parameter updates')
    elif probe:
        details=dict(task='fit SAE on frozen prefix states and measure six expert-pair losses',
            objective='MSE per element, FP32 Adam, seed-specific TopK SAE. No LM updates.',
            batch=spec['dictionary']['batch'],accumulation=1,replicas=1,
            inputs='train hidden states, DEV calibrated probes, EVAL forced pair NLL',
            resume='step 3 -> 6 optimizer and deterministic shuffled state order',
            logging='train/<checkpoint>/s<seed>/{F,G,X}/tensorboard, dual states and updates')
    else:
        c=spec['train']
        details=dict(task='scale comparison, '+spec['variant'],objective=c['objective'],batch=c['micro_batch_size'],
            accumulation=c['gradient_accumulation_steps'],replicas=4,targets=262144,
            resume='step 2 -> 3, optimizer, four ranks of sampler/RNG, full model, EMA-free bias, scheduler',
            logging='train/tensorboard, updates and effective target events, raw LM and total losses',
            schedule='A0 LR zero on first optimizer step, 1000 step warmup to 0.0003 and then flat',
            inputs='Same sample and target mask hashes as A0 across 3816 steps')
    cert=dict(owner='research/small-model-moe/main/explore/1217_unet_moe/log.md',
         monitor_owner='Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0',
         scope='Spot analysis 2 cards' if probe else 'single-node four RTX 5090 reserved, same scale as A0',
         execution_surface='acp',job=state,receipt=read(submit),resource_profile=profile,image_id='shphd-lite-0911',
         gates='dry run, ALLOW_SUBMIT and PROTOCOL_APPROVED, strict registered inputs, SHA, replay before training or measurement',
         devices=gpus,command=plan,inputs=inputs,activation=(ver/'job.sh').read_text(),train_config=spec,training=details,
         gpu_used=True,roots=dict(release=str(ver),results=str(run),logs=str(rec/'pod')),
         startup=(run/'start').read_text().strip(),terminal=(run/'DONE').read_text().strip(),
         monitoring='scheduler, pod, verified per-step records and reloaded checkpoints',
         engineering=('frozen readback, hashes and CE with native routing' if frozen else read(run/'engineering_checked.json')),
         completion=read(run/('verified.json' if frozen else 'train_checked.json')),
         validation_hashes={str(p):sha(p) for p in hfiles},retries=int('retry_of' in spec),retry_of=spec.get('retry_of'),
         eligibility='exploratory, independent scientific acceptance by researcher')
    save(base/'execution_certificate.json',cert)
    print('verified',state['name'],profile,cert['terminal'],flush=True)
    return cert
if __name__=='__main__':certificate(sys.argv[1])

