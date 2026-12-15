"""Numeric extension. Generate a new treatment table only. Route and update code stays byte-identical."""
import csv,hashlib,os,subprocess,json,sys,math
from pathlib import Path
B=Path(os.environ['WORK']);P=Path(__file__).parent
read=lambda f:list(csv.DictReader(open(f)))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()

def arms():
    table=read(B/'stats2/a0_avg.csv')
    vals={(v['mode'],v['objective'],v['ref'],v['block']):float(v['estimate']) for v in table if v['relation']=='all'}
    split=lambda mode,obj,ref:tuple(vals[mode,obj,ref,b] for b in 'QKV')
    joint=lambda mode,obj,ref:(vals[mode,obj,ref,'QKV'],)*3
    p=split('event','margin','copy')
    tab={
        'D':(.65,)*3,
        'isolate':(0,)*3,
        'D_event':joint('event','nll','qa'),
        'D_proxy':p,
        'mean_joint':joint('mean_grad','nll','qa'),
        'copy_joint':joint('event','nll','copy'),
        'mean_blocks':split('mean_grad','nll','qa'),
        'event_blocks':split('event','nll','qa'),
        'copy_blocks':split('event','nll','copy'),
        'proxy_noQ':(0,p[1],p[2]),
        'proxy_noK':(p[0],0,p[2]),
        'proxy_noV':(p[0],p[1],0),
        'proxy_noQK':(0,0,p[2])}
    return tab

def run(out,start=121301,n=32,steps=150000,cpus=6):
    dst=B/out;dst.mkdir()
    def line(name,row):return '        {"'+name+'",A,'+','.join(format(v,'.17g') for v in row)+',false,false,false,1,1}'
    old=(P/'finite.cpp').read_text()
    start0=old.index('    vector<Arm> arms={')
    end0=old.index('    const int w=',start0)
    control='    vector<Arm> arms={\n'+',\n'.join(line(name,k) for name,k in arms().items())+'};\n'
    cpp=(old[:start0]+control+old[end0:]).replace('D,M,V/2 eps .01','D,isolate,D_event eps .01')
    assert cpp.count('isolate')==2
    src=dst/'only.cpp';src.write_text(cpp)
    files=[P/'finite.cpp',Path(__file__),src,B/'stats2/a0_avg.csv',B/'finite2/values.txt']
    (dst/'inputs.sha256').write_text(''.join(sha(f)+'  '+str(f)+'\n' for f in files))
    (dst/'compiler.txt').write_bytes(subprocess.check_output(['g++','--version']))
    cmd=['g++','-O3','-fno-math-errno','-fno-trapping-math','-march=native','-std=c++17','-fopenmp',src,'-o',dst/'effective']
    subprocess.run(cmd,check=True)
    subprocess.run([dst/'effective',dst,str(n),str(steps),str(start),B/'finite2/values.txt'],check=True,env=dict(os.environ,OMP_NUM_THREADS=str(cpus)))
    for seed in range(start,start+n):
        for key in ('D','isolate','D_event','D_proxy'):
            f=f'{seed}_{key}.trace'
            actual=(dst/f).read_bytes()
            assert actual==(B/'finite2'/f).read_bytes()[:len(actual)]
            if steps==150000:assert len(actual)==(B/'finite2'/f).stat().st_size
        for k in (1,2,3,101):
            if k<=steps:
                f=f'{seed}_{k}.batch'
                assert sha(dst/f)==sha(B/'finite2'/f)
    note=dict(steps=steps,seeds=n,start=start,controls=4*n,arms=len(arms()),cpus=cpus,source=sha(src))
    print(json.dumps(note))
    (dst/'complete.json').write_text(json.dumps(note,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
