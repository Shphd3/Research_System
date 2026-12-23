"""Reconstruct the main matched quantities by explicit question pairs, no bootstrap helper."""
from pathlib import Path
import csv, json, numpy as np,sys
o,r,j=map(Path,sys.argv[1:4])
panel=json.loads((o/'questions.json').read_text())
def get(name,**cond):
    with (j/(name+'.csv')).open() as f:
        row,=[a for a in csv.DictReader(f) if all(a[k]==str(v) for k,v in cond.items())]
    return float(row['est'])
for case in sys.argv[4:]:
    base=np.load(r/f'{case}_ask.npz')
    cross=np.load(r/f'check_{case}_ask.npz')
    def calc(x,c=None):
        changes=[]
        for i in range(0,len(panel),2):
            for left,right in [(i,i+1),(i+1,i)]:
                k=panel[left]['correct']
                if c is not None and k//2!=c:continue
                changes.append((float(x[left,0,k])-float(x[right,0,k]))-(float(x[left,0,k^1])-float(x[right,0,k^1])))
        return sum(changes)/len(changes)
    errs=[]
    for k in ['Q','ffn','other','phrase','wrongQ']:
        errs.append(get('question',case=case,path='A-'+k,lex=0,wording='all',measure='I')-(calc(base['A'])-calc(base[k])))
    for k in ['other_x','other_mix','other_joint','phrase_x','rand_x']:
        errs.append(get('qswap',case=case,measure=k,lex=0,wording='all',metric='I')-(calc(cross['A'])-calc(cross[k])))
    person,vehicle=[calc(base['no_mid'],c)-calc(base['no_early'],c) for c in (0,3)]
    errs.append(get('depth',case=case,path='no_mid-no_early',lex=0,wording='all',measure='first_minus_second',objects='people-vehicles')-person+vehicle)
    for file,prefix,keys in [('natural','',['ffn','both','att','ends']),('ffn','check_',['ffn','att','route','inputs'])]:
        z=[np.load(r/f'{prefix}{case}_{dom}.npz') for dom in ('web','news')]
        for k in keys:
            val=sum(np.sum(v[k].astype(float)-v['A']) for v in z)/sum(v[k].size for v in z)
            errs.append(get(file,case=case,domain='mixed',measure=k)-val)
    assert max(map(abs,errs))<1e-7,errs
    print(case,len(errs),'verified means. Max error',max(map(abs,errs)))
