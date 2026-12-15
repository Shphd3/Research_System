from paired import *
from static import gram_margin,writejl,capture,score,capture_readout
from dclm import make
def run(name,id):
    seed()
    r,p=make(json.load(open(WORK/'repeated/index.json')))
    path=WORK/id/name;path.mkdir(parents=True)
    start=time.time()
    spec=CONFIG['checkpoints'][name]
    e=FrozenLM(CONFIG,spec)
    check=dict(start=time.time(),model=name,layers=spec['layers'],gpu=torch.cuda.get_device_name(),
        data_sha=sha(WORK/'repeated/index.json'),code={p:sha(Path(__file__).parent/p) for p in ['dclm.py','static.py','measure_stream.py']})
    dump(path/'first.json',check)
    for i,x in enumerate(r):x['index']=i
    for kind in ['nll','margin']:
        sub=r if kind=='nll' else [x for x in r if x['role']=='rep']
        saved={k:[] for k in spec['layers']}
        for j,u in enumerate(parts(sub,12)):
            if kind=='nll':
                logit,fac=capture(e,spec['layers'],u);score(u,logit)
            else:
                g,fac,errors=capture_readout(e,spec['layers'],u,j==0)
                if j==0:dump(path/'gradient_verify.json',errors)
            for k in saved:saved[k].append(fac[k])
            if j%25==0:note(name,kind,j)
        for k in spec['layers']:
            dev=[tuple(x.cuda() for x in a) for a in saved.pop(k)]
            gram_margin(dev,len(sub),path/f'{kind}_L{k}.npz')
            del dev;gc.collect();torch.cuda.empty_cache()
    with torch.no_grad():
        for j,u in enumerate(parts(sorted(p,key=lambda x:len(x['ids'])),20)):
            score(u,e.logits(make_batch(u,PAD)))
            if j%40==0:note(name,'behavior',j)
    writejl(path/'raw.jsonl',r+p)
    dump(path/'complete.json',dict(model=name,rows=len(r),extra=len(p),peak=torch.cuda.max_memory_allocated(),seconds=time.time()-start,files={f.name:sha(f) for f in path.iterdir() if f.is_file()}))
    note('dclm complete',name,time.time()-start)
if __name__=='__main__':run(*sys.argv[1:])
