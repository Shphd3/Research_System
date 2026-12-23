from meetdata import *
def deltas():
    out=[]
    for s in [500,1000]+tim():
        p=J.parent/'1223_write_mechanism'/f'full-{s}_fresh.npz' if s<3000 else J/f'web_{s}.npz'
        z=np.load(p)
        ch={}
        for name in ['K','F','KF']:
            d=z['6_dn_first'+name].astype(float)-z['6_dn_'+name].astype(float)
            ch[name]=d.mean(-1)
            assert d.shape==(256,32)
            np.testing.assert_allclose(arr(web(s,'same_reader',name)),arr(stats(ch[name],1)),atol=2.e-10)
        for name,v in [*ch.items(),('F-K',ch['F']-ch['K']),('nonadd',ch['KF']-ch['K']-ch['F'])]:
            r=dict(step=s,component=name,positive=int((v>0).sum()),trials=8192,**stats(v,1))
            out.append(r)
            if name=='F-K':print(s,'F-K',np.round(arr(r),5),r['positive'])
    writecsv('web_delta.csv',out)
if __name__=='__main__':deltas()
