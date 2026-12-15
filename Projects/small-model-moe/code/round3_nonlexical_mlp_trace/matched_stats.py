from analysis import *
def run():
    summary=[];raw=[]
    for m in BASE:
        rows=content(OUT/f'matched_fp32_{m}.jsonl');assert len(rows)==len({r['id'] for r in rows})==90
        controls={c['id']:c for src in ('proof','natural') for c in content(OUT/(src+'_panel.jsonl'))}
        for r in rows:
            a,b=r['base'];ci=controls[r['id']]
            rec=dict(id=r['id'],family=r['family'],model=m,corpus=r['corpus'],orig=a,flip=b,screen_wrong=ci['scores'][m][0]<0,wrong=a<0,eligible=abs(b-a)>=.25,mode=ci['mode'],identity_noise=max(abs(u-v) for u,v in zip(r['base'],r['jobs']['identity'])))
            for k,(x,y) in r['jobs'].items():
                rec[k]=recover(r,k);rec[k+'_transfer']=((x-a)+(b-y))/2
            for k in ('old','new','ov','layer'):
                if k in rec:
                    rec[k+'_excess']=rec[k]-rec[k+'rand']
                    rec[k+'_abs_excess']=abs(rec[k+'_transfer'])-abs(rec[k+'rand_transfer'])
            raw.append(rec)
    df=pd.DataFrame(raw);df.to_csv(OUT/'matched_precision_patches.csv',index=False)
    for (m,src),z in df.groupby(['model','corpus']):
        for g,d in [('all',z),('screened_errors',z[z.screen_wrong]),('replayed_errors',z[z.wrong])]:
            for k in ('old','new','ov','layer','old_excess','new_excess','ov_excess','layer_excess','old_abs_excess','new_abs_excess','ov_abs_excess','layer_abs_excess','identity_noise'):
                est,lo,hi,n,nf=boots(d[k],d.family)
                summary.append(dict(model=m,corpus=src,group=g,metric=k,estimate=est,ci_low=lo,ci_high=hi,n=n,families=nf))
    write('matched_precision_summary',summary)
if __name__=='__main__':run()
