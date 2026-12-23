"""A fixed-capacity linear decoder trained on a different writing of the same 48 occupations.
Two-alternative score and open-set score are intentionally separate."""
from analysis16 import *
from parts_stats import read_sem
def label(s,idx):
    tasks=json.loads((out/f'{s}_{idx}.json').read_text())
    return np.asarray([2*r['g']+r['t'] for r in tasks])[::2]
def train(x,z):
    mu=x.mean(0);sd=x.std(0).clip(min=1.e-7)
    x=(x-mu)/sd
    y=np.eye(48)[z]
    w=np.linalg.solve((x.T@x)/len(x)+np.eye(x.shape[1])*.01,x.T@(y-y.mean(0))/len(x))
    return mu,sd,w,y.mean(0)
def apply(m,x):return (x-m[0])/m[1]@m[2]+m[3]
def report(case):
    tabs=[];preds={}
    for source in ['direct','action']:
        for v in [0,1]:
            trainfile=np.load(out/f'{case}_native_{source}_{1-v}.npz')
            testfile=np.load(out/f'{case}_native_action_{v}.npz')
            y=label('action',v)
            z=label(source,1-v)
            assert np.array_equal(y,z)
            _,_,m,_,_=read_sem(case,'action',v)
            n=len(y);j=np.arange(n)
            table=Table(case,source+'ToAct'+str(v),24,n)
            accu=[]
            for t in range(10):
                a=trainfile[f'x{t}'][::2].astype(float); x=testfile[f'x{t}'][::2].astype(float)
                reg=train(a,z);r=apply(reg,x)
                gap=r[j,y]-r[j,y^1]
                direct=(testfile['head7'][::2] if t==7 else testfile['head8'][::2])
                nativegap=direct[j,y%2]-direct[j,(y%2)^1]
                score=(gap>0);accu.append(score.astype(float))
                table.add(f'pair{t}',score)
                table.add(f'open{t}',r.argmax(-1)==y)
                table.add(f'both{t}',score&score[j^4])
                preds[f'{source}{v}_{t}']=gap
                if t in (7,8):
                    table.add(f'nativeHead{t}',nativegap>0)
                    table.add(f'hiddenOnly{t}',(nativegap<=0)&score)
                    table.add(f'Ewrong{t}',(m['E']<=0)&score)
                    table.add(f'Bwrong{t}',(m['B']<=0)&score)
                    table.add(f'EwrongAcorrect{t}',(m['E']<=0)&(m['A']>0)&score)
                    table.add(f'BwrongAcorrect{t}',(m['B']<=0)&(m['A']>0)&score)
            table.add('eightMinusSeven',accu[8]-accu[7])
            table.add('nineMinusSeven',accu[9]-accu[7])
            tr=table.finish();tabs.extend(tr)
            print(case,source,v,' '.join(q['metric']+' '+str(round(q['est'],3)) for q in tr if q['metric'] in ['pair0','pair3','pair6','pair7','pair8','pair9','open7','open8','Ewrong7','BwrongAcorrect7']))
    dump(f'{case}_probes.csv',tabs)
    np.savez(out/f'{case}_probes.npz',**preds)
if __name__=='__main__':
    for arg in sys.argv[1:]:report(arg)
