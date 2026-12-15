import argparse,hashlib
from data import OUT,OLD,content
from engine import Engine,headsets,controls,torch,np
from frozen import append
def vpath(m,setname,id):
    return OUT/'vectors'/f'{m}_{setname}_{hashlib.sha256(id.encode()).hexdigest()[:18]}.npy'
@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('setname');ap.add_argument('--follow',action='store_true');ap.add_argument('--batch',type=int,default=10);a=ap.parse_args()
    name,setname=a.model,a.setname
    cases=content(OLD/'proofwriter_verified.jsonl' if setname=='history' else OUT/(setname+'_panel.jsonl'))
    (OUT/'vectors').mkdir(exist_ok=True)
    engine=Engine(name)
    if a.follow:
        from choose import design
        config=design(name)
    dest=OUT/f"{setname}_{name}_{'follow' if a.follow else 'trace'}.jsonl"
    done={r['id'] for r in content(dest)} if dest.exists() else set()
    for i,c in enumerate(cases):
        if c['id'] in done:continue
        engine.setup(c); jobs=[]; extra={}
        if a.follow:
            if setname=='history' and c['group']=='correct':continue
            cg=config[c['id']] if c['id'] in config else config['external']
            old,_=headsets(engine.r,c['family'])
            active=cg['new_heads']
            jobs=[('identity','heads',[]),('new','heads',active),('newrand','heads',controls(engine.r,active))]
            if setname=='natural':
                extra['trace']=engine.trace()[0]
                jobs.extend([('old','heads',old),('oldrand','heads',controls(engine.r,old))])
                for l,k in cg['layers']:
                    jobs.extend([(f'transfer_{l}_{k}','patch',(l,k)),(f'transferrand_{l}_{k}','random',(l,k))])
            if c['group']!='correct':
                from choose import donor_delta
                extra['donors']=[]
                for j,(l,k) in enumerate(cg['layers']):
                    donor,vec=donor_delta(name,setname,c,engine,cg,l,k);extra['donors'].append(donor)
                    jobs.extend([(f'rescue{j}','rescue',(l,k,vec)),(f'sham{j}','sham',(l,k,vec))])
            extra['layers']=cg['layers'];extra['new_heads']=active
        else:
            trace,vec=engine.trace();extra['trace']=trace
            np.save(vpath(name,setname,c['id']),vec)
            if setname=='proof':
                old,random=headsets(engine.r,c['family'])
                jobs.extend([('old','heads',old),('oldrand','heads',random)])
                if name=='qwen06':jobs.extend([('ov','ov',old),('ovrand','ovrand',old)])
                jobs.extend((f'h_{l}_{h}','heads',[(l,h)]) for l,n in engine.r.heads.items() for h in range(n))
            if setname=='proof' or setname=='history' and c['group']=='wrong':
                for l in range(len(engine.layers)):
                    for k in ('attention','mlp'):
                        for kind in ('patch','random'):jobs.append((f'{kind}_{l}_{k}',kind,(l,k)))
        result=engine.runjobs(jobs,batch=a.batch)
        row=dict(id=c['id'],family=c['family'],group=c['group'],model=name,base=engine.base,jobs=result,**extra)
        with dest.open('a') as f:append(f,row)
        print(i+1,len(cases),c['id'],len(jobs),flush=True)
if __name__=='__main__':main()
