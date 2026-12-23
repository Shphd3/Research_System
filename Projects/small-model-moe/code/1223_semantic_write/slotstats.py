from statcommon import *
from probes21 import readout
def main():
    rs=[];ff=[];out=[]
    for a,s in allpoints():
        tag=dict(model=a,step=s)
        p=J/f'slot_{key(a,s)}.npz'
        if not p.is_file():continue
        feat=np.load(p)
        layers=sorted([int(k[6:]) for k in feat.files if k.startswith('native')])
        for t in layers:
            opts=['native','zero','two','now','old','no0']
            root=readout(feat[f'native{t}'])
            for ix,u in enumerate([0,*[v for v in layers if v<=t]]):
                ff.append(dict(**tag,t=t,source=u,weight=feat[f'weights{t}'][:,:,ix].mean(),amplitude=feat[f'norms{t}'][:,:,ix].mean(),
                    weighted=feat[f'weighted{t}'][:,:,ix].mean(),**{f'h{k}':v for k,v in enumerate(feat[f'weights{t}'][:,:,ix].mean(0))}))
            for mode in opts:
                z=readout(feat[f'{mode}{t}'])
                for g in range(3):
                    val=hit(z[...,g]);delta=val-hit(root[...,g])
                    rs.append(dict(**tag,t=t,variant=mode,level=g+1,accuracy=val.mean(),**stats(delta.mean(-1))))
        q=J/f'slot_read_{key(a,s)}.npz'
        if not q.exists():continue
        z=np.load(q);orig=margin(z,'native')
        for mode in opts:
            alt=margin(z,mode)
            for g in range(3):
                d=orig[...,g]-alt[...,g]
                out.append(dict(**tag,t=7,variant=mode,level=g+1,orig_acc=hit(orig[...,g]).mean(),post_acc=hit(alt[...,g]).mean(),**stats(d.mean(-1)),absd=abs(d).mean()))
    for k,d in [('slot_probes',rs),('slot_weights',ff),('slot_action',out)]:
        if d:writecsv(k+'.csv',d)
    for r in out:
        if r['level']==3:print(r['model'],r['step'],r['variant'],r['post_acc'],r['mean'],r['l95'],r['h95'])
if __name__=='__main__':main()
