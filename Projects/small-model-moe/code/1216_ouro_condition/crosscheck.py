"""Cross time and K/V on a matched set, plus an independent table and wording check."""
from when import channels,MODES,data,ROOT,torch,load_model
from instrument import track,baseline
from tables import prompts,Path,np,json
from inputs import sha, WEIGHT_SHA
import time,sys
EXTRA=dict(V4=('','4'),K4=('4',''),early=('23','23'),noV4=('234','23'),noK4=('23','234'))
MODES.update(EXTRA)

def predict(model,state,kw,pos):
    h=state;weights=[]
    for t in range(1,4):
        with track(pos) as w:
            for layer in model.model.layers:
                h=layer(h,**kw,current_ut=t)
            h=model.model.norm(h)
        weights.append(torch.stack(w,1).double().mean((1,2)))
    return model.lm_head(h[:,-1:].contiguous())[:,0],torch.stack(weights,1)

@torch.inference_mode()
def check(tag):
    out=ROOT/tag
    out.mkdir(exist_ok=False)
    meta={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    meta.update(model=WEIGHT_SHA,original=sha(ROOT/'when.json'),repeat=sha(ROOT/'repeat.json'))
    net=load_model()
    for form,bankname in [(0,'main'),(3,'wording')]:
        rows=data('when')+data('repeat') if form==0 else data('repeat')
        a=prompts(rows,form,0)
        bank=ROOT/f'r2/{bankname}_bank.npz'
        meta[bankname]=sha(bank)
        s=int(a['loc'][0,0]);offset=s-a['loc'].min()
        shift=torch.tensor(np.load(bank)['shop'][:,0,offset],device='cuda')
        np.savez(out/f'{bankname}.npz',**a)
        for k in range(0,len(a['x']),16):
            x,pos,code,cell=[torch.tensor(a[v][k:k+16],device='cuda') for v in ['x','pos','code','cell']]
            base,states=baseline(net,x,[24])
            h=states[24];edit=h.clone()
            shops=cell[:,0]
            edit[:,s]=(h[:,s].float()+(shift[shops^1]-shift[shops])).bfloat16()
            assert ((h!=edit).any(2).sum(1)==1).all()
            streams=[{},{}];ref=[];record={}
            for j,state in enumerate((h,edit)):
                with channels(net,s,output=streams[j]):
                    ref.append(predict(net,state,states['common'],pos))
            assert torch.equal(base,ref[0][0])
            for mode in MODES:
                with channels(net,s,source=streams,mode=mode):
                    z,w=predict(net,h,states['common'],pos)
                if mode in ['old','all']:
                    gold=ref[int(mode=='all')]
                    assert torch.equal(z,gold[0]) and torch.equal(w,gold[1])
                assert torch.isfinite(z).all() and torch.isfinite(w).all()
                record[mode]=z.argmax(-1).cpu().numpy()
                record[mode+'_tied']=((z==z.max(1,keepdim=True).values).sum(1)>1).cpu().numpy()
                record[mode+'_weight']=w.cpu().numpy()
            if form==0 and k<128:
                with np.load(ROOT/f'r3/b{k:03d}.npz') as old:
                    for mode in MODES.keys()-EXTRA.keys():assert np.array_equal(old[mode],record[mode])
            np.savez(out/f'{bankname}_{k:03d}.npz',**record)
            print(bankname,k+16,time.strftime('%T'),flush=True)
    (out/'done.json').write_text(json.dumps(dict(meta=meta,modes=MODES,verified=True)))
if __name__=='__main__':check(sys.argv[1])
