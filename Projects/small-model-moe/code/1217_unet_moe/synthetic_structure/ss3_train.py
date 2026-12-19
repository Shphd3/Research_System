"""Target-preserving SS3 entry point. All SS2 executables and snapshots stay unchanged.

External arms can set st.build, st.step, st.train, st.coefficient, st.config,
EXTRA_FILES and then call suite(). An external recipe must preserve the two-input
model API and must never carry learnt state between siblings or conditions.
"""
import argparse
import shutil

from ss3_tasks import *
import ss_train as st
import torch
import torch.nn.functional as F

EXTRA_FILES = []
STANDARD = ('flat0','flat','shared','residual','all_residual','nested','parallel_prob','serial_cap')
build,step,train,coefficient = st.build,st.step,st.train,st.coefficient
_ORIGINAL = {k:globals()[k] for k in ('build','step','train','coefficient')}
_CONFIG,_SUMMARIZE = st.config,st.summarize


class Contents(st.Contents):
    def targets(self,cell):
        v = self.v
        a,x = v['test_plan'],v['test_raw']
        role = v['role_'+cell][a,x]
        target = (a>=4)&v['target'][a-4]
        for name in ['seen','zero']:
            for group,flag in [('',a>=4),('target_',target),('donor_',~target)]:
                base = self.mask[name]&flag
                self.mask[group+name] = base
                self.mask[group+name+'_base'] = base&(role==0)
                self.mask[group+name+'_modify'] = base&(role==1)
        assert self.mask['target_seen'].sum()==1536
        assert self.mask['target_zero'].sum()==512
        assert self.mask['target_zero_modify'].sum()==self.record['audit']['held_modified']*32
        y,t = [v[cell][v[j+'_plan'],v[j+'_raw']] for j in ('train','test')]
        assert digest(y)==self.record['targets'][cell]
        self.coarse_truth = t.copy()
        use = a>=4
        self.coarse_truth[use] = v['bases'][v['p'][a[use]-4],x[use]]
        return [*self.train,torch.from_numpy(y).long().cuda().view(END,BATCH)],t


@torch.no_grad()
def evaluate(m,content,truth):
    m.eval()
    capture = []
    hook = None
    if m.__class__.__name__=='Marginal':
        def readout(module,inputs,value):
            # The four first experts share this head. Capture only that call.
            if not capture and value.ndim==3 and value.shape[0]==4:
                capture.append(value)
        hook = m.pred.register_forward_hook(readout)
    batch = {}
    def put(key,v): batch.setdefault(key,[]).append(v.detach())
    try:
        for x,z in zip(*(v.split(4096) for v in content.test)):
            capture.clear()
            o = m(x,z)
            top = o['weights'].float().topk(2,dim=-1)
            assert torch.allclose(top.values.sum(1),torch.ones_like(top.values[:,0]),atol=1.e-5)
            put('choices',top.indices)
            put('confidence',top.values[:,0])
            put('logits',o['logits'])
            for k in ('hard_logits','hard_pred','soft_routes','direct','coarse_pred','hard_coarse_pred'):
                if k in o: put(k,o[k])
            for k in ('coarse','hard_coarse'):
                val = o.get(k+'_logits',o.get(k))
                if val is not None:
                    put(k+'_logits' if val.ndim==2 else k+'_pred',val)
            if capture:
                path = o['soft_routes'][:,:4]
                conditional = capture[0].softmax(2).transpose(0,1)
                p = (conditional*path[:,:,None]).sum(1)
                h = conditional[torch.arange(len(x),device=x.device),path.argmax(1)]
                put('coarse_logits',p.clamp_min(1.e-10).log())
                put('hard_coarse_logits',h.clamp_min(1.e-10).log())
    finally:
        if hook is not None: hook.remove()
        m.train()
    arrays = {}
    for key,chunks in batch.items():
        v = torch.cat(chunks)
        assert len(v)==len(truth)
        if key.endswith('logits'):
            prefix = key[:-len('logits')]
            y = content.coarse_truth if 'coarse' in key else truth
            ce = F.cross_entropy(v.float(),torch.as_tensor(y,device=v.device,dtype=torch.long),reduction='none')
            assert torch.isfinite(ce).all()
            arrays[prefix+'pred'] = v.argmax(-1).cpu().numpy().astype('u1')
            arrays[prefix+'nll'] = ce.cpu().numpy()
        else:
            dtype = 'u1' if key=='choices' or key.endswith('pred') else 'f2'
            arrays[key] = v.cpu().numpy().astype(dtype)
    return arrays


def summarize(mask,outputs,y):
    summary = _SUMMARIZE(mask,outputs,y)
    for k,item in outputs.items():
        correct = item['pred']==y
        row = summary[k]
        for key,ix in mask.items():
            row[key+'_n'] = int(ix.sum())
            row[key+'_correct'] = int((ix&correct).sum())
        if k=='review':
            for key in ('target_seen','target_zero','target_zero_modify'):
                origin = mask[key]&(outputs['x16']['pred']==y)
                row[key+'_was_right'] = int(origin.sum())
                row[key+'_lost'] = int((origin&~correct).sum())
    return summary


def config(item,cell,mode,bundle):
    cfg = _CONFIG(item,cell,mode,bundle)
    cfg.update(seed=100000+item['family'],family=item['family'],sibling=item['sibling'],
               ss3_protocol=sha(HERE/'ss3_tasks.py'),ss3_source=sha(HERE/'ss3_train.py'))
    return cfg


def freeze(root,tag,arms,cells,lr):
    path = root/'src'
    path.mkdir(parents=True)
    names = ['sources.py','ss_inputs.py','ss_tasks.py','ss_train.py','ss_model.py','gates.py',
             'ss_extra.py','ss_likelihood.py','ss_group.py','ss3_tasks.py','ss3_train.py','ss3_audit.py']
    origin = {}
    for f in [HERE/n for n in names]+[Path(x).resolve() for x in EXTRA_FILES]:
        dest = path/f.name
        if dest.exists():
            assert sha(f)==sha(dest),('source filename collision',f)
        else:
            shutil.copyfile(f,dest)
        origin[str(f)] = sha(f)
    extras = {str(f.resolve()):sha(f) for f in [BASE/'engine.py',BASE/'universal.py',
        BASE/'../1216_causal_experts/events.py',BASE/'../1215_attention_update_allocation/telemetry.py']}
    strict(['um1217_inputs_ss_reader','um1217_inputs_'+tag],root/'access.json')
    readm = verify('inputs/ss_reader')
    data = verify('inputs/'+tag)
    assert data['kind']==KIND and data['reader']==sha(ROOT/'inputs/ss_reader/manifest.json')
    assert data['steps']==END and data['batch']==BATCH and data['snapshots']==list(GRID)
    for f in ('ss_tasks.py','ss3_tasks.py','sources.py'):
        assert sha(path/f)==data['files'][f]
    cert = ROOT/'certificates'/tag
    reference = read(cert/'manifest.json')
    check_files(cert,reference['files'])
    assert reference['dataset']==sha(ROOT/'inputs'/tag/'manifest.json')
    assert reference['kind']==KIND and len(data['records'])==reference['worlds']
    assert sha(path/'ss3_audit.py')==reference['files']['ss3_audit.py']
    extras[str(cert/'manifest.json')] = sha(cert/'manifest.json')
    shutil.copyfile(LOG,root/'prior.md')
    spec = dict(data=tag,digest=reference['dataset'],reader=data['reader'],origin=origin,
                source={f.name:sha(f) for f in path.iterdir()},extras=extras,torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),mem=int(torch.cuda.get_device_properties(0).total_memory),
                readers=[a['parameters'] for a in readm['records']],lr=lr,modes=list(arms),
                cells=list(cells),prior=sha(root/'prior.md'),launch=sys.argv,
                families=data['families'],split=data['split'],kind=KIND)
    save(root/'config.json',spec)
    return data,spec


# Bind at import time. External wrappers are free to replace or decorate these.
st.Contents,st.config,st.freeze = Contents,config,freeze
st.evaluate,st.summarize = evaluate,summarize


def _execute(name,tag,arms,cells,lr,check_only):
    assert name.startswith('ss_') and len(set(arms))==len(arms)
    assert len(set(cells))==len(cells) and set(cells)<=set(CELLS)
    root = ROOT/name
    root.mkdir()
    data,spec = st.freeze(root,tag,arms,cells,lr)
    st.qualification(root,data,spec,arms)
    if check_only:return
    results = []
    reference = {}
    for item in data['records']:
        w,family = item['w'],item['family']
        content = st.Contents(tag,item)
        order = list(product(cells,arms))
        rng(w,506).shuffle(order)
        for cell,mode in order:
            cfg = st.config(item,cell,mode,spec)
            assert cfg['seed']==100000+family
            arm = f'w{w}_{cell}_{mode}'
            dest = root/'train'/arm
            metrics = st.train(dest,cfg,content)
            assert metrics['step']==END and metrics['tokens']==END*BATCH
            # Old phase must match across C and all siblings conditional on N.
            # N switches the old answer and cannot share an old trajectory.
            update = np.load(dest/'updates.npz')['rows']
            standard = mode in STANDARD
            for key,value in [
                (('seed',family,'standard' if standard else mode),metrics['start']),
                (('old',family,mode,cell[3]),digest(update[:WARM]))]:
                assert reference.setdefault(key,value)==value,('trajectory mismatch',key,w)
            results.append(dict(w=w,family=family,sibling=item['sibling'],mode=mode,
                                cell=cell,name=arm,sha=metrics['sha']))
        print('aligned',family,w,len(order),flush=True)
    assert len(results)==len(data['records'])*len(cells)*len(arms)
    for f,h in spec['source'].items():assert sha(root/'src'/f)==h
    save(root/'alignment.json',[dict(key=k,value=v) for k,v in reference.items()])
    seal(root,dict(id='um1217_'+name,checks=spec['source'],records=results,kind=KIND,
                   families=data['families'],split=data['split']))
    register(name)


def suite(name,tag,arms,cells=CELLS,lr=.003,check_only=False):
    for key,prior in _ORIGINAL.items():
        if globals()[key] is not prior:
            setattr(st,key,globals()[key])
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    with torch.cuda.stream(torch.cuda.Stream()):
        _execute(name,tag,arms,cells,lr,check_only)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('tag')
    a.add_argument('--arms',nargs='+',default=STANDARD)
    a.add_argument('--cells',nargs='+',default=CELLS)
    a.add_argument('--lr',type=float,default=.003)
    a.add_argument('--check-only',action='store_true')
    o = a.parse_args()
    suite(o.name,o.tag,o.arms,o.cells,o.lr,o.check_only)

