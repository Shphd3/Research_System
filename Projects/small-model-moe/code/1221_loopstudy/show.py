from stats import *
l=Path(sys.argv[1])
def read(name):return list(csv.DictReader((l/(name+'.csv')).open()))
rows=read('facts')
I={(r['case'],r['task'],int(r['lex']),r['path'],r['measure']):np.array([float(r[k]) for k in ['est','lo','hi']]) for r in rows}
def get(case,t,a,k,m):return I[case,t,a,k,m]
if __name__=='__main__':
 for c in SCENARIOS:
    for a in [0,1]:
        vals=lambda task,k,metric:get(c,task,a,k,metric)
        print(c,a,'one:',*[round(vals('one','A',m)[0],3) for m in ['acc','both','C']], 'AE:',*[round(vals('one','AE',m)[0],3) for m in ['C','acc','both','ce']], 'AB:',round(vals('one','AB','C')[0],3),'two:',*[round(vals('two','A',m)[0],3) for m in ['acc','both','acc_first','acc_last','C']])
