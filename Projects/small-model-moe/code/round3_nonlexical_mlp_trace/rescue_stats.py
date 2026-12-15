from analysis import *
def run():
    data=[];metrics=[]
    for m in BASE:
        r=content(OUT/f'matched_rescue_{m}.jsonl')
        assert len(r)==len({v['id'] for v in r})==83
        for v in r:
            a,b=v['base'];u=v['jobs']['rescue'][0];z=v['jobs']['sham'][0]
            data.append(dict(model=m,corpus=v['corpus'],id=v['id'],family=v['family'],orig=a,wrong=a<0,identity_shift=v['jobs']['identity'][0]-a,margin=u,random_margin=z,gain=u-a,random_gain=z-a,gain_excess=u-z,rescued=int(u>0),random_rescued=int(z>0),flip_excess=int(u>0)-int(z>0)))
    df=pd.DataFrame(data);df.to_csv(OUT/'matched_rescue_raw.csv',index=False)
    for (m,src),v in df[df.wrong].groupby(['model','corpus']):
        for k in ('gain','random_gain','gain_excess','rescued','random_rescued','flip_excess'):
            est,lo,hi,n,nf=boots(v[k],v.family)
            metrics.append(dict(model=m,corpus=src,metric=k,estimate=est,ci_low=lo,ci_high=hi,n=n,families=nf))
    write('matched_rescue_summary',metrics)
if __name__=='__main__':run()
