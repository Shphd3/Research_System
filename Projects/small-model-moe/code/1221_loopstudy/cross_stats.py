from stats import *
o,l=map(Path,sys.argv[1:3])
assert len(sys.argv[3:])==8 and len(set(sys.argv[3:]))==8,"expected 8 cases, source cases.sh"
panel=json.load(open(o/'cross.json'))
N=len(panel);i=np.arange(N);w=weights(32)
def get(k):return np.array([r[k] for r in panel])
y,cue,question,order=get('correct'),get('phrase'),get('q'),get('order')
word=(i>=2048)*1
sel={'original':word==0,'alt':word==1,'match':word==cue,'mismatch':word!=cue,'all':word>=0,'first':order==question,'last':order!=question}
def group(v):
    return v.reshape(2,32,-1).mean((0,2))
def pick(v,m):
    return (v[m].reshape(32,-1).mean(-1) if np.all(word[m]==word[m][0]) else group(v[m]))
rows=[]; diff=[];store={};allok=True;index={}
for case in sys.argv[3:]:
    file=o/f'cross_{case}.npz'
    if not file.exists():allok=False;continue
    raw=dict(np.load(file))
    for a in [0,1]:
        dct={}
        for k,v in raw.items():
            score=v[:,a].astype('f8')
            t=score[i,y]-score[i,y^1]
            u=score[i^1,y]-score[i^1,y^1]
            opts=np.stack([y,y^1,y[i^1],y[i^1]^1],1)
            z=score[i[:,None],opts];ok=(z[:,0]>z[:,1:].max(1))
            dct[k]=dict(T=t,U=u,I=t-u,acc=1.*ok,both=(ok&ok[i^1])*1.,word=score[i,y],gap4=z[:,0]-z[:,1:].max(1))
        for path,keys in dict(AB=['A','B'],right7=['B','W7'],right8=['A','W8'],old_vs_wrong=['B','W8'],question_by_round=['A','W8','W7','B'],neutral7=['B','N7'],neutral8=['A','N8'],wrong=['W8','W7']).items():
            dct[path]={m:sum(dct[k][m]*(-1)**j for j,k in enumerate(keys)) for m in dct['A']}
        for path,v in dct.items():
            comp={}
            for sub,mask in sel.items():
                cols={k:pick(x,mask) for k,x in v.items()}
                comp[sub]=cols
                if sub=='all':store[case,a,path]=cols['I']
                rows+=ci(cols,w,case=case,lex=a,substrate=sub,path=path,n=mask.sum(),groups=32)
            rows+=ci({k:comp['match'][k]-comp['mismatch'][k] for k in v},w,case=case,lex=a,substrate='matched_minus_other',path=path,n=N,groups=32)
        print(case,a,' '.join(str(k)+' %.4f'%store[case,a,k].mean()for k in ['A','B','W7','W8','AB','right7','right8','old_vs_wrong']),'match-mismatch %.4f'%(pick(dct['A']['I'],sel['match'])-pick(dct['A']['I'],sel['mismatch'])).mean(),flush=True)
for c in ['nomix-15259','unet2-15259','full-15259']:
    if (c,0,'AB') in store:
        for a in [0,1]:
            diff+=ci({k:store[c,a,k]-store['base-15259',a,k] for k in ['A','B','W7','W8','AB','right7','right8','old_vs_wrong','question_by_round']},w,case=c,vs='base-15259',lex=a,n=N,groups=32)
write((l if allok else o)/'cross.csv',rows)
write((l if allok else o)/'cross_diff.csv',diff)
