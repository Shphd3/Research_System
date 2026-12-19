"""Compute paired comparisons after averaging the eight matched draws, not treating them as data."""
from summarize import *
import statistics
def matched():
    a=read(OUT/'matched.csv')
    paired=[]
    for (s,t,j,l,b),v in groups(a,'seed town job template block').items():
        x=v[0];assert x['draw']=='0' and len(v)==9
        row=dict(seed=s,town=t,job=j,template=l,block=b,correct=int(x['correct']),source_rules=int(x['source_rules']))
        for k in ['delta','default_vs_truth','default_vs_others','flip']:
            row[k]=float(x[k]);row[k+'_other']=mean(v[1:],k)
        paired.append(row)
    write(OUT/'pairs.csv',paired)
    out=[]
    for (b,),vals in groups(paired,'block').items():
        for tag,v in [('all',vals),('correct',[r for r in vals if r['correct']])]:
            for sd,data in [('pool',v)]+[(key[0],dat) for key,dat in groups(v,'seed').items()]:
                o=dict(block=b,start=tag,seed=sd,templates=len(data),rules=len(groups(data,'seed town job')),n_worse=sum(r['delta']>0 for r in data),default_gains=sum(r['default_vs_truth']>0 for r in data),n_flips=int(sum(r['flip'] for r in data)))
                o.update(more_harm=sum(r['delta']>r['delta_other'] for r in data),n_rules_more_harm=sum(mean(q,'delta')>mean(q,'delta_other') for q in groups(data,'seed town job').values()))
                for k in ['delta','default_vs_truth','default_vs_others']:
                    o[k]=mean(data,k);o[k+'_other']=mean(data,k+'_other');o[k+'_contrast']=o[k]-o[k+'_other']
                out.append(o)
                if sd=='pool':print(b,tag,*list(o.values())[3:10],*[round(1000*o[k],4)for k in list(o)[10:]])
    write(OUT/'conflict.csv',out)
def spectrum():
    weights=ROOT.parent/'1205_looped_layer_exp1/paired_r4_finish/final.pt'
    state=torch.load(weights,map_location='cpu',weights_only=False,mmap=True)['model']
    rows=[]
    for b in 'QKVO':
        s=np.linalg.svd(state['layer.w_'+b.lower()+'.weight'].numpy().astype('float64'),compute_uv=False)
        for k,sigma in enumerate(s,1):
            rows.append(dict(block=b,k=k,sigma=sigma,sigma_over_first=sigma/s[0],energy=sum(s[:k]**2)/(s@s)))
    write(OUT/'singular.csv',rows)
if __name__=='__main__':
    matched();spectrum()
