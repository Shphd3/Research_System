"""Change only surface forms upon replay. Fit and evaluation counters cannot mix."""
from word_fit import *
import csv
def js(p):return json.load(open(p))
@torch.no_grad()
def run(folder,tag):
    d=WORK/folder;out=WORK/tag;out.mkdir()
    cfg=js(d/'done.json');rep=cfg['rep'];base=17100 if rep=='span' else 17200
    splits=['train','test','paraphrase']
    tables={k:Table(rep,k) for k in splits}
    boards={k:t.panel(base+40,nc=NC,each=EACH) for k,t in tables.items()}
    for b in boards.values():
        for key in ('rec_s','rec_p','s','p','k','y'):
            assert torch.equal(b[key],boards['test'][key])
    assert all(np.array_equal(v.cpu().numpy(),np.load(d/'test_cases.npz')[k]) for k,v in boards['test'].items())
    rec=[];deltas=[];errors=[]
    for key in range(base+21,base+29):
        folder=d/str(key)
        c=js(folder/'conditions.json')
        assert c['state']==sha(folder/'final.pt')
        state=torch.load(folder/'final.pt',map_location='cuda',weights_only=False)
        assert state['step']==8000 and state['seed']==key
        p=state['parameters'];spec=state['conditions'];r=rates(spec)
        ref=np.load(folder/'scores.npz')['history'][-1]
        for split in splits:
            t=tables[split];b=boards[split]
            raw=t.u
            for ab in ['none','role','surname','job']:
                t.u=raw.clone()
                if ab in ('role','surname'):t.u[:,64:]=0.
                if ab=='surname':t.u[:,:32]=0.
                if ab=='job':t.u[:,32:64]=0.
                a=inspect_groups(routed(t,b,p,r,True),NC,EACH).cpu().numpy()
                if ab=='none' and split=='test':
                    error=np.max(abs(a-ref));errors.append(float(error));assert error<2e-5,error
                for j,(name,qk,v) in enumerate(spec):
                    for g,sl in [('common',slice(0,1)),('ignore',slice(1,13)),('joint',slice(13,25)),('all_tail',slice(1,25))]:
                        arr=a[j,sl]
                        rec.append(dict(rep=rep,split=split,seed=key,tag=name,drop=ab,group=g,avg=arr[:,0].mean(),
                            worst=arr[:,0].max(),top1=arr[:,1].mean(),mass=arr[:,2].mean()))
                t.u=raw
    fcsv(out/'byseed.csv',rec)
    from collections import defaultdict
    tab=defaultdict(list)
    for x in rec:tab[tuple(x[k] for k in ('split','tag','drop','group'))].append(x)
    for (spl,tag,ab,g),items in tab.items():
        assert len(items)==8
        u=dict(rep=rep,split=spl,tag=tag,drop=ab,group=g)
        for k in ['avg','worst','top1','mass']:
            val=np.array([a[k] for a in items])
            u.update({k:val.mean(),k+'_min':val.min(),k+'_max':val.max()})
        deltas.append(u)
    fcsv(out/'transfer.csv',deltas)
    dump(out/'verified.json',dict(error=max(errors),device=torch.cuda.get_device_name(),same_structures=NC+24*EACH,n=8))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
