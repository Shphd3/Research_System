"""U39. Teacher-free diagnostic use of labels is confined to test-time donor selection.
Compare all Q x K x V x M choices in the last decoder attention at identical inputs.
"""
from interchange import *

def split_read(m,z,a,to,j):
    assert m.read_heads==1 and m.address=='none' and m.source=='cf'
    for key in 'kv':
        torch.testing.assert_close(z[key][:,:43],a[key][:,:43],rtol=1e-5,atol=1e-5)
    def read(q,k,v):
        # The last query can see the entire prefix. No future positions.
        r=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None])[:,0,0]
        return m.dec_attn.o_proj(r)
    variants={}
    def collect(label,q,k,v):
        r=read(q,k,v)
        if label in ('none','qkv'):
            origin=z if label=='none' else a
            torch.testing.assert_close(r,origin['value'],atol=1e-4,rtol=2e-5)
            torch.testing.assert_close(predict(m,origin['merged'],r),origin['logits'],atol=3e-4,rtol=1e-4)
        for prefix,state in [('',z),('m_',a)]:
            variants[prefix+label]=predict(m,state['merged'],r)
    for label in ('none','q','k','v','qk','qv','kv','qkv'):
        collect(label,*[(a if key in label else z)[key] for key in 'qkv'])
    for key in ['k','v','kv']:
        for idx in [43,44]:
            kv={}
            for t in 'kv':
                h=z[t].clone()
                if t in key:h[:,idx]=a[t][:,idx]
                kv[t]=h
            for prefix,state in [('',z),('q',a)]:
                collect(f'{prefix}{key}{idx}',state['q'],kv['k'],kv['v'])
    for label,ii in [('wrong',to.astype(np.int64)),('other',j)]:
        oldq=a['q'][torch.as_tensor(ii,device=a['q'].device)]
        collect(label+'_q',oldq,z['k'],z['v'])
        collect(label+'_qkv',oldq,a['k'],a['v'])
    return variants

def main(tag='u39',device='cuda'):
    out=ROOT/'analysis'/tag;out.mkdir()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    all_rows=[]
    for source in SOURCE:
        rows=[]
        for dose in ['H','L']:rows+=cases(source,82400,dose,out,device,split_read)
        all_rows+=rows
        print(source,' '.join('%s=%.2f'%(kind,100*np.mean([r['paired'] for r in rows if r['level']=='H' and r['category']=='held' and r['change']==kind])) for kind in 'none q k v qk qv kv qkv m_q m_k m_v m_qk m_qv m_kv m_qkv other_q wrong_q'.split()),flush=True)
    write(out/'swaps.csv',all_rows)
    for f in ['what_read.py','interchange.py','cross.py','ranked.py','engine.py','book_score.py']:
        shutil.copy(HERE/f,out/f)
    seal(out,dict(stage=tag,source=SOURCE,device=torch.cuda.get_device_name(),metric='paired per within-level question, no training',cases=len(all_rows)))
if __name__=='__main__':main(*sys.argv[1:])
