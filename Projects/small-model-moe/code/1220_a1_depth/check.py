from pathlib import Path
import os,json,hashlib,sys,subprocess
base=Path(os.environ['A'])
files={"model_1422500.pt":"80dea9ec70e4cf725644573f63a45ec4ffa7a2a191286be0c4d1eb8e8a868174","model_1000.pt":"cec5dbcb2e5be16d22c46654876d09489b15af7f90e3c1e9676b1308326352e1","model_50000.pt":"b936465af0b5b845155ccd3328c31b0d648f8d6f48a06fd1090de51746fe41bc","source.tar":"2798575336b3232fbd39636af08ed7a548237eb87585b3ed93f19110a3dab629"}
check='model_'+str(int(sys.argv[1]))+'.pt'
probes=[]
for file in [check,'source.tar']:
    h=hashlib.sha256()
    with open(base/'input'/file,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    assert h.hexdigest()==files[file],file
    probes.append({'path':file})
id='a1_loop4_'+sys.argv[1]
cat=base/(id+'_catalog.json')
payload=dict(schema_version=1,projects=[],assets=[dict(id=id,title_cn='创智四轮单层循环模型与留出样本',category='model_checkpoint',payload_status='MODEL_STATE_PRESENT',locations=[dict(path=str(base/'input'),expected='directory',probes=probes)])])
cat.write_text(json.dumps(payload,ensure_ascii=False))
subprocess.run([sys.executable,'tools/check_assets.py','--strict','--catalog',str(cat),'--asset',id,'--json'],stdout=open(base/(id+'_check.json'),'w'),check=True)
