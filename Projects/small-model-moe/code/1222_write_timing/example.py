from evaluate import O,L,arms
import re,math,json,sys
import numpy as np
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(O.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
def dec(x):return tok.decode(np.asarray(x).reshape(-1).tolist())
d=dict(np.load(O/'15259_main.npz'))
data=np.load(O/'main.npz')
xs=data['ids']
y=d['target']
def sample(i,t):
    ix=xs.shape[1]-32+t
    return dict(slot=i,row=int(data['row'][i]),target_index=ix,prefix=dec(xs[i,ix-27:ix]),target=dec(y[i,t]),nll={k:float(d[k][i,t]) for k in arms},first={k:dec(d['top_'+k][i,t]) for k in arms})
def get(case):
    good=d['top_A']==y; alt=d['top_D']==y
    for i,t in np.argwhere((good&~alt) if case=='lost' else (alt&~good)):
        i,t=int(i),int(t);row=sample(i,t)
        j=row['target_index']
        if not re.fullmatch(' [A-Za-z]+',row['target']):continue
        if j==xs.shape[1]-1 or re.match('[a-zA-Z]',dec(xs[i,j+1])):continue
        yield row
if __name__=='__main__':
    if len(sys.argv)==1:
        for case in ['lost','fixed']:
            for j,a in zip(range(5),get(case)): print(case,j,a['slot'],a['target_index'],a['prefix'],a['target'],a['first']['A'],a['first']['D'])
    else:
        rows={k:next(x for j,x in enumerate(get(k)) if j==int(i)) for i,k in zip(sys.argv[1:],['lost','fixed'])}
        print(rows)
        (L/'examples.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
