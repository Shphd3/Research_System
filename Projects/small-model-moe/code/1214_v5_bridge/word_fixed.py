"""A distinct fixed-field sensitivity. The primary span run stays unchanged."""
from word_fit import *
def run_fixed(base,folder):
    d=WORK/folder;d.mkdir();seed(17211)
    source=WORK/base
    meta=json.load(open(source/'result.json'));rep='fixed'
    z=next(x for x in meta['all'] if x['rep']==rep)['accepted']['row']
    arg=source/rep/'accepted.pt';model=torch.load(arg,map_location='cuda',weights_only=False)
    assert model['source']==sha(WORK/'field2/bank.npz')
    p={b:y[z] for b,y in model['model'].items()}
    tr,dev,test=[Table(rep,n) for n in FAMILY[:3]]
    check(p,tr,d/'smoke')
    dump(d/'inputs.json',dict(acquired=sha(arg),source=sha(Path(__file__)),core=sha(Path(__file__).with_name('word_fit.py')),
        rep=rep,selected=z,device=torch.cuda.get_device_name()))
    # Independent test geometry in exactly the same query distribution. The main calibration stays separate.
    pc={k:y[None] for k,y in p.items()};mats={};out=[]
    for n,key in zip(FAMILY,[17230,17103,17240,17250]):
        tab=Table(rep,n);b=tab.panel(key,nc=NC,each=EACH)
        for drop in [None,'surname','role','job']:
            a=scores(tab,b,pc,drop).softmax(-1)
            h=inspect_groups(exact(a,pc['V'],b),NC,EACH).cpu().numpy()
            mats[n+'_'+str(drop)]=h
            for j,x in enumerate(h[0]):out.append(dict(split=n,drop=drop if drop else 'none',group=j,risk=x[0],correct=x[1],mass=x[2]))
        if n=='test':np.savez_compressed(d/'test_cases.npz',**{k:y.cpu().numpy() for k,y in b.items()})
    fcsv(d/'initial.csv',out);np.savez_compressed(d/'initial.npz',**mats)
    panel=dev.panel(17103,nc=NC,each=EACH);selections=[]
    for tag in ('shared','reweight','QK','V','all'):
        config=[(tag,q,v) for q,v in itertools.product(RATES,RATES)]
        h=path_run(d/('dev_'+tag),p,tr,dev,panel,config,17210,2400)
        selections+=grade(h,config)
    fcsv(d/'search.csv',selections)
    decision=decide(selections);dump(d/'selected.json',decision)
    note('selected',decision['conditions'])
    panel=test.panel(17240,nc=NC,each=EACH)
    for key in range(17221,17229):path_run(d/str(key),p,tr,test,panel,decision['conditions'],key,8000)
    dump(d/'done.json',dict(steps=8000,per_arm=N*8000,num_seeds=8,arms=9,rep=rep))
if __name__=='__main__':run_fixed(sys.argv[1],sys.argv[2])
