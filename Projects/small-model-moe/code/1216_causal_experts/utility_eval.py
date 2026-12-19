"""Repeat the pre-specified functional test on untouched later documents."""
from sae_nesting import *

def test(src,sel,tag):
    data=ROOT/'corpus_a3';init=ROOT/src;choose_dir=ROOT/sel
    for f in (data,init,choose_dir):verify(f)
    assert json.load(open(choose_dir/'manifest.json'))['partition']=='dev'
    out=ROOT/tag;out.mkdir()
    for f in ['utility_eval.py','sae_nesting.py','sae_real.py']:shutil.copy(HERE/f,out)
    rows=np.load(data/'eval.npy')
    assert rows.shape==(4096,257)
    freq=np.load(ROOT/'text/groups.npy')
    g=keys(rows[:,:-1],len(freq))
    first=((freq[rows[:,1:]]>=2)&~previous(rows,len(freq))).reshape(-1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    table=[];effects=[];counts=[]
    for lm in SEEDS:
        m=restore(BASE/f's{lm}_{ARM}')
        x=capture(m,rows)
        designs=[]
        for s in SAES:
            case=f'l{lm}s{s}';p=init/case
            a=load_one(p)
            direct=json.load(open(choose_dir/(case+'.json')))
            base=json.load(open(p/'selection.json'))
            assert len(base)>=16 and len(direct)>=16
            counts.append(dict(case=case,qualified=len(direct),positive=sum(v['positive'] for v in direct),
                       chosen_positive=sum(v['positive'] for v in direct[:16]),
                       overlap=len({v['child'] for v in direct[:16]}&{v['child'] for v in base[:16]})))
            for method,order in [('utility',direct),('coactive',base)]:
                name=case+'_'+method
                result,q,i,v=plan(a,x,order[:16],g,256,lm*13+s,name)
                table.extend(result)
                edits=directions(a,i,v,q,lm*41+s)
                designs.append(dict(case=name,match=q,edits=edits,category=first[q[:,:2]]))
                print(name,'pairs',len(q),flush=True)
                del i,v
        del x
        evaluate(m,rows,designs)
        for design in designs:effects.extend(report(design,out))
        del m,designs
    dump(out/'selection.csv',counts)
    dump(out/'association.csv',table)
    dump(out/'interventions.csv',effects)
    seal(out,dict(data=sha(data/'manifest.json'),selection=sha(choose_dir/'manifest.json'),
           source=sha(init/'manifest.json'),first_low=int(first.sum()),
           note='All selection decisions use DEV, previous SAE fitted on train. Repeated documents across pairs and models.'))
if __name__=='__main__':test(sys.argv[1],sys.argv[2],sys.argv[3])
