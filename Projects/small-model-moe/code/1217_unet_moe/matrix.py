"""A fully specified release and a single worker for independent arms."""
from engine import *
import argparse

def config(stage,model,world_id,dose,smoke):
    dataset='inputs/'+stage.get('data','lookup')+('' if stage.get('shared_data') else str(world_id))
    p=ROOT/dataset/'manifest.json'
    meta=read(p)
    m=dict(model)
    label=m.pop('label')
    if 'parent' in m:
        assert 'fork' not in stage
        stage=dict(stage,fork=m.pop('parent'))
    split=m.pop('split',None)
    teacher=m.pop('teacher',None)
    post_rates=m.pop('post_rates',stage.get('post_rates'))
    floor=m.pop('floor',None)
    guard=m.pop('guard',None)
    refine=m.pop('refine',None)
    context_gain=m.pop('context_gain',None)
    refresh=m.pop('refresh',stage.get('refresh',0))
    lr=m.pop('lr',stage.get('lr',.002))
    rates=m.pop('rates',stage.get('rates',{}))
    decoder_rates=m.pop('decoder_rates',None)
    arch=dict(vocab=meta['vocab'],span=meta['span'],balance='raw',route='flat',dim=96,heads=4,hidden=96)
    arch.update(stage.get('base',{}));arch.update(m)
    lb=float(stage.get('lb',.01)) if arch['balance']=='aux' else 0.
    c=dict(label=label,seed=int(stage.get('seed_offset',100000))+int(world_id),world=int(world_id),task=meta['kind'],batch=stage.get('batch',64),
           data=dataset,dose=dose,epochs=stage.get('epochs',1),asset_hash=sha(p),arch=arch,lb=lb,lr=lr,rates=rates,
           decay=stage.get('decay',.01),bf16=stage.get('bf16',True),graph=stage.get('graph',True),smoke=smoke,
           registry={'balance':dict(coefficient=lb,formula='E*dot(selected counts/(B*T*k), mean full expert softmax)',layers='single MoE, all input positions')},
           task_config=stage.get('task_config',{}))
    if stage.get('compact'):
        assert stage['compact'] is True and c['task']=='natural'
        c['compact']=True
    if smoke and c['task']=='natural' and c['task_config'].get('split')=='eval':
        c['task_config']=dict(c['task_config'],split='dev')
    if arch.get('engine')=='per_layer':
        c['registry']['balance'].update(layers='all MoE layers, mean of auxiliary terms, individual loads in layer-major order',
           formula='mean_layer(E*dot(selected counts/(B*T*2), mean full expert softmax))',
           selection_bias_step=.001 if arch['balance']=='bal' else 0.)
    if arch.get('engine')=='per_layer' and 'resolution' in arch:
        c['registry']['balance'].update(layers='all MoE layers, mean per-layer terms, loads normalized by each active length',
           formula='mean_layer(E*dot(selected counts/(B*T_layer*2), mean full expert softmax))')
    if decoder_rates:
        qk_keys={'coarse_qk','fine_qk'} if arch.get('competition') else {'decoder_qk'}
        if arch.get('engine')=='per_layer':
            qk_keys={'fine_query','condition_query'} if arch.get('coupling') else {'decoder_query'}
            qk_keys|={'decoder_key'}
        assert not rates and set(decoder_rates)<=qk_keys|{'decoder_vo'}
        assert 'fork' not in stage and not post_rates
        c['decoder_rates']=decoder_rates
    if arch.get('engine')=='group_route':
        c['registry']['balance'].update(formula='mean_group(E * dot(group_load, mean_group_prob))',
                   layers='all positions, each group independently chooses Top-k; load trace is average over groups')
    if arch.get('engine')=='roles' and arch.get('partition','both')=='both':
        c['registry']['balance']['formula']='E*dot(selected counts/(B*T*k), mean concat(softmax(first),softmax(second))/2)'
    if 'fork' in stage:
        from branch import annotate
        assert isinstance(split,dict)
        annotate(c,stage,split)
    else:assert split is None
    if context_gain is not None:
        assert arch['engine']=='cross' and arch['site']=='after' and not refine and not guard
        assert not teacher and not post_rates and not decoder_rates
        assert 'fork' not in c or split
        assert set(context_gain)=={'k','site','source','width','rate'}
        c['context_gain']=context_gain
    if refine is not None:
        if 'engine' not in arch:
            # The saved plain model is identical to Cross with q,k,v=M,
            # the unmodified full post-attention state and the same number of heads.
            # Use only after matching the stored, unmodified configuration above.
            assert 'fork' in c and arch['route']=='flat' and set(arch)<=set(
                'vocab span balance route dim heads hidden experts front kernel'.split())
            arch=dict(arch,engine='cross',source='mm',carrier='merged',site='after',
                      use='state',match_init='free',address='none',rule='soft')
            c['arch']=arch
        assert ((arch['engine']=='cross' and arch['site']=='after' and arch['use'] in ('read','state')) or
                (arch['engine']=='multiscale' and arch['esrc']=='rr' and refine.get('separate') and refine['site']=='full'))
        assert 'fork' in c and split and not guard and c['task']=='books'
        assert refine['site'] in ('full','router','read')
        c['refine']=refine
    if guard is not None:
        assert split and 'fork' in c and c['task']=='books' and arch['engine']=='cross'
        assert arch['site']=='after' and arch['use']=='read'
        c['guard']=guard
    if floor is not None:
        assert 'fork' in c and 1.e-8<float(floor)<=.01 and split
        c['floor']=floor
    if post_rates:
        assert 'fork' not in stage and c['task']=='books' and not rates
        c['post_rates']=post_rates
    if teacher is not None:
        assert ((arch.get('engine')=='cross' and arch['site']=='after' and arch['rule']=='soft') or
                (arch['engine']=='multiscale' and refine and teacher['args']['mode'] in ('clean','broken')))
        assert 0<float(teacher['weight'])<=4 and set(teacher)=={'weight','args'}
        c['teacher']=teacher
        c['registry']['teach']=dict(coefficient=teacher['weight'],formula='trained only, individual delta added to attention, shared norm and head, sampled targets',**teacher['args'])
        if teacher['args']['mode'] in ('clean','broken','choice','scramble','remap','prior_only'):
            assert refine and c['task']=='books' and c['task_config']['last']
            c['registry']['teach']['formula']='negative log likelihood before correction with additive noise; choice marginalizes over hidden states via routing probabilities'
    if refresh:
        assert c['task']=='books' and type(refresh)==int and 0<refresh<=768
        c['refresh']=refresh
    return c

def jobs(stage,smoke):
    for seed in (stage['worlds'][:1] if smoke else stage['worlds']):
        for i,m in enumerate(stage['models']):
            for dose in (stage.get('doses',['H','L'])[:1] if smoke else stage.get('doses',['H','L'])):
                yield '%s_%s_%02d_%s'%(seed,dose,i,m['label']),config(stage,m,seed,dose,smoke)

def worker(recipe,where,smoke,rank=0,size=1):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    torch.cuda.set_device(int(os.environ.get('GPU_ID','0')))
    print('DEVICE',rank,size,torch.cuda.current_device(),torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,flush=True)
    stage=read(recipe)
    where.mkdir(parents=True,exist_ok=True)
    record=[];last=None;bundle=None
    for j,(name,c) in enumerate(jobs(stage,smoke)):
        if j%size!=rank:continue
        out=where/name
        if (out/'metrics.json').exists():
            assert read(out/'config.json')==c and read(out/'metrics.json')['sha']==sha(out/'final.pt')
            print('kept',name)
            rec=read(out/'metrics.json')
            if 'fork' in c:
                from branch import control
                control(c,out)
        else:
            key=(c['data'],c['dose'],c['batch'],c['epochs'],c.get('refresh',0),c['seed'])
            if key!=last:
                bundle=None
                bundle=world(c)
                torch.cuda.synchronize()
                last=key
            with torch.cuda.stream(torch.cuda.Stream()):
                rec=run(c,out,bundle)
        record.append((name,rec['sha']))
        if smoke and (j==0 or (c['arch']['balance']=='bal' and j<3) or c['label'] in stage.get('restart_labels',[])):
            dest=where/(name+'_resume')
            if not (dest/'metrics.json').exists():
                if bundle is None or last!=(c['data'],c['dose'],c['batch'],c['epochs'],c.get('refresh',0)):
                    bundle=world(c)
                    torch.cuda.synchronize()
                    last=(c['data'],c['dose'],c['batch'],c['epochs'],c.get('refresh',0))
                with torch.cuda.stream(torch.cuda.Stream()):
                    run(c,dest,bundle,resume=out/('step%d.pt'%(rec['info']['steps']-4)))
            save(dest/'restart.json',compare_restarts(out,dest))
        gc.collect()
    assert record
    save(where/('worker_%d.json'%rank),record)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('recipe',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--smoke',action='store_true');a.add_argument('--rank',type=int,default=0);a.add_argument('--size',type=int,default=1)
    worker(**{('where' if k=='out' else k):v for k,v in vars(a.parse_args()).items()})
