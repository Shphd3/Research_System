from infer import *
@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(122121);torch.use_deterministic_algorithms(True)
    for case in ['base','full30']:
        net,f=pp.load(case)
        pol=np.load(O/f'policy_{case}.npz')
        offset=0
        for d in ['dclm','news','wiki','math']:
            ids=np.load(old/f'data_{d}.npz')['ids']
            saved=np.load(old/f'{case}_{d}.npz')
            use=pol['chosen'][offset:offset+len(ids)]
            test=pol['test'][offset:offset+len(ids)]
            assert np.isin(use,[0.,1.]).all()
            offset+=len(ids)
            idx=np.arange(128,144)
            hit=(ids[:,None,:144]==ids[:,129:,None]) & (np.arange(144)<=idx[:,None])
            pos=hit.argmax(-1)
            valid=(hit.sum(-1)==1)&(pos>=1)&(pos<idx)
            chosen=np.where(valid,pos,1)
            batches=[]
            for i in range(0,len(ids),32):
                sl=slice(i,i+32)
                batch=torch.tensor(ids[sl],device='cuda').long()
                _,_,feats=run(net,f,batch[:,:144],128,torch.tensor(use[sl],device='cuda').bool(),torch.tensor(chosen[sl],device='cuda'))
                def loss(h):return -logp(net,h).gather(-1,batch[:,129:,None]).squeeze(-1)
                batches.append({key:(loss(v) if v.ndim==3 else v).cpu().numpy() for key,v in feats.items() if key not in ['power','qangle','rnorm']})
            data={n:np.concatenate([b[n] for b in batches]) for n in batches[0]}
            err=np.abs(data['native']-saved['A']).mean()
            gap=np.abs(data['mixed']-np.where(use,saved['A'],saved['B']))[test].mean()
            print(case,d,err,gap)
            assert max(err,gap)<.001 and all(np.isfinite(v).all() for v in data.values())
            np.savez(O/f'patch_{case}_{d}.npz',valid=valid,pos=pos,**data)
if __name__=='__main__':main()
