"""Audit common initial weight slices, separate expert and head hashes, and replay dependency order."""
from util import *
from transfer import create
from compensate import backbone
from growth import paired_parent
import torch,sys

def digest(items):
    h=hashlib.sha256()
    for k,v in items:
        h.update(k.encode())
        if torch.is_tensor(v):v=v.detach().cpu().numpy()
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()

def audit(stage):
    cfg=json.load(open(HERE/'recipes'/(stage+'.json')))
    shape=json.load(open(ROOT/cfg.get('data','text')/'manifest.json'))
    w=cfg.get('dim',256)
    seen={};n=0
    def same(k,v):
        assert seen.setdefault(k,v)==v,(stage,arm,k)
    for group in cfg['queues']:
        finished=set()
        for arm in group:
            torch.manual_seed(cfg['seeds'][0])
            m=create(arm,dim=w,vocab=shape['vocab'],span=shape['span'],rank=cfg.get('rank',w//2),
                     layers=cfg.get('layers',4),heads=cfg.get('heads',4))
            from paired_width import joint_hashes,is_control
            hashes=joint_hashes(m)
            if hashes:
                same('ordinary_sha256',hashes['ordinary_sha256'])
                if 'aligned_' in arm and 'additional_sha256' in hashes:
                    same('additional_sha256',hashes['additional_sha256'])
            same('paired_initial' if is_control(arm) else 'initial',digest(backbone(m)))
            state=m.state_dict()
            if getattr(m,'_fair_installed',False):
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
                extra=digest((k,v) for k,v in state.items() if k.startswith('intra_extra_ffns.'))
                family='aligned' if model.startswith('aligned_') else 'direct'
                if model.startswith('aligned_'):
                    same(('aligned_experts',is_control(arm)),extra)
                    model=model.removeprefix('aligned_')
                head=model.split('_',6 if model.startswith('grouped_') else 4)[-1]
                check=digest((k,v) for k,v in state.items() if not k.startswith(('birth_', 'intra_', 'fair_', 'blocks.')))
                same('head_'+head,check)
                same(family+'_experts_'+head,extra)
                if model.startswith('grouped_'):
                    group,_,feature=model.split('_',4)[1:4]
                    index=(family if family=='aligned' else 'direct_'+head,group,feature)
                    same(index,digest((k,v) for k,v in state.items() if k.startswith('intra_routers.')))
                same('plain_'+head,digest((k,v) for k,v in backbone(m)))
            if hasattr(m,'birth_step') and paired_parent(arm):assert paired_parent(arm) in finished
            n+=1;finished.add(arm)
    print('verified',stage,n,seen['initial'],len(seen),flush=True)

if __name__=='__main__':
    for stage in sys.argv[1:]:audit(stage)

