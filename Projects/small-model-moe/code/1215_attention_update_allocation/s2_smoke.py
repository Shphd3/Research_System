from s2 import *
def check():
    w=makeworld(12952,'cpu','reversed')
    p=Path(os.environ['ROOT'])/'cpu_newsmoke2'
    m=warm(w,p/'pre',True)
    write_json(p/'pre'/'manifest.json',annotate(w))
    s=setup(m,w,'o')
    v=setup(m,w,'v')
    condition_dirs(m,w,s)
    for k,(_,_,d) in FAMS.items():
        ss=v if k=='value'else s
        path=p/k
        y=train_run(w,m,ss,path,'new',d,k,LR,trace_check=True,steps=3,factory=configure(k,2))
        nm,_,state=rebuild(m,w,ss,k,2,path/'final.pt')
        assert abs(y['hist'][-1]['tail']-evaluate(nm,w)['tail'])<1.e-6
        di=diagnose(nm,w)
        q=deployment(nm,w)
        assert q['prefix_diff']<1.e-4
        print(k,q['max_diff'],q['sparse_max'],q['step_arg'],di.get('swap',{}).get('tail'))
if __name__=='__main__':check()
