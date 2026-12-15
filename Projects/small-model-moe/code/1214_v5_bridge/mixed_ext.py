from mixed import *
import csv
def run_ext(dest):
    d=WORK/dest;d.mkdir()
    seed()
    rows,db,base,hashed=dataset()
    e=Native('qwen06',19,rows)
    first=WORK/'mixed1'
    info=json.load(open(first/'index.json'))
    assert base==info['samples'] and info['hashed']==hashed.tolist() and np.all([np.array_equal(v,info['arrays'][k]) for k,v in db.items()])
    info.update(expanded=sha(Path(__file__)),first=sha(first/'search.csv'))
    dump(d/'index.json',info)
    setup_smoke(e,d/'native');rcheck(e,db,d/'reload')
    search=[]
    for row in csv.DictReader(open(first/'search.csv')):
        search.append({k:(v if k=='tag' else (v=='True' if k=='pass_guard' else float(v))) for k,v in row.items()})
    ext=RATES+(.0016,.0032)
    for tag in ['tuned','weighted','QK','V','all']:
        expand=[(tag,a,b) for a in ext for b in ext if a not in RATES or b not in RATES]
        for j in range(2):
            spec=expand[8*j:8*(j+1)]
            a=group(e,db,hashed,spec,'dev',14141,d/('tune_'+tag+str(j)))
            search.extend(score(a,spec))
    assert len(search)==125
    fcsv(d/'search.csv',search)
    locked=decide(search);locked.update(primary=json.load(open(first/'chosen.json'))['dev_gain'])
    dump(d/'chosen.json',locked)
    note('locked',locked['settings'],locked['dev_gain'])
    for s in range(14201,14209):
        group(e,db,hashed,locked['settings'][:-1],'test',s,d/f'trial_{s}')
        group(e,db,hashed,locked['settings'][-1:],'test',s,d/f'rand_{s}',True)
    dump(d/'complete.json',dict(seq=e.nseq,finished=time.time(),ntrial=8,train_per_trial=16*T,groups=len(list(d.glob('*/conditions.json')))))
if __name__=='__main__':run_ext(sys.argv[1])
