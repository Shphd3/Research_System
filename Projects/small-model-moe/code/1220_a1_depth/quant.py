"""Same prefix and suffix as the PCA runs. Reuse the direct packed three-bit codec."""
from measure import *
from summarize import ci_table
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'1220_kv'))
import value_quant as q3
@torch.inference_mode()
def check(step):
    x,m=panel()
    ref=json.loads((OUT/f'{step}.json').read_text())
    assert m['panel_hash']==ref['panel_hash']
    ck=torch.load(IN/f'model_{step}.pt',weights_only=True,map_location='cpu',mmap=True)
    net=LoopedTransformer(Config()).eval()
    net.load_state_dict(ck['model'])
    net.cuda()
    torch.backends.cuda.matmul.allow_tf32=False
    item={'B':None,'H':q3.signed_hadamard(D).cuda(),'levels':torch.tensor(q3.normal_levels(3),device='cuda'),'bits':3}
    vals=[]
    for ids in x[256:].split(16):
        states,lg=run(net,ids[:,:-1])
        y=ids[:,START+1:]
        lp,base=score(lg,y)
        p=lp.exp()
        row={'base':base.mean(1)}
        for r,(_,_,_,v,a) in enumerate(states):
            v=v[:,1:START]
            bits,s=q3.encode(None,v,item)
            assert bits.numel()+2*s.numel()==len(ids)*98816
            rec=q3.decode(bits,s,item)@item['H'].T
            pred,read=replay(net,states,r,rec)
            logp,loss=score(pred,y)
            row[str(r+1)+'_v']=vec_energy(rec-v)/vec_energy(v)
            row[str(r+1)+'_read']=vec_energy(read-a[:,START:])/vec_energy(a[:,START:])
            row[str(r+1)+'_kl']=((lp-logp)*p).sum(-1).mean(-1)
            row[str(r+1)+'_delta']=(loss-base).mean(-1)
        vals.append({k:a.cpu().numpy() for k,a in row.items()})
    data={k:np.concatenate([t[k] for t in vals]) for k in vals[0]}
    assert np.max(abs(data['base']-np.load(OUT/f'{step}.npz')['base']))<1e-6
    for key in ['v','read','kl','delta']:data['4minus1_'+key]=data['4_'+key]-data['1_'+key]
    stats=ci_table(data,np.random.default_rng(1220))
    np.savez(OUT/f'q3_{step}.npz',**data)
    (OUT/f'q3_{step}.json').write_text(json.dumps(stats,indent=1))
    print(step,{k:v for k,v in stats.items() if k.endswith('_delta')})
if __name__=='__main__':check(int(sys.argv[1]))
