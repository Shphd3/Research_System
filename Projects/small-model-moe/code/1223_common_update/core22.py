import csv,sys,time,math,json,os,collections
from runner21 import Replay,gpu,init,load,setup,np,torch,F,Path,sha,ck,TOP
from tasks import enc,labels
from model import apply_rope_q
from probe import rep,native_sdpa
W=Path(os.environ['XW']);E=Path(os.environ['XE']);R=Path(os.environ['XR'])
def rows(split):return sorted([x for x in map(json.loads,open(E/'items.jsonl')) if x['split']==split],key=lambda x:(x['id'],x['w']))
def csvout(name,x):
    with open(E/(name+'.csv'),'w',newline='') as f:
        d=csv.DictWriter(f,list(x[0]));d.writeheader();d.writerows(x)
def start():
    init();setup(122322)
    for a in json.load(open(E/'assets.json'))['assets']:assert sha(Path(a['locations'][0]['path']))==a['identity']['file_sha256']
    return load('base',61036)
def rot(p,k):return apply_rope_q(k,p.c,p.s)
def key(p,i):
    n=p.n
    return n.kn_b[0](n.body_wk[0](p.u[i]).view(len(p.x),p.t,4,128).transpose(1,2))
def pack(p):
    k1=key(p,1);k2=key(p,2)
    for i,k in [(1,k1),(2,k2)]:assert (rot(p,k)-p.mem[i][0]).abs().max()<1e-4
    return torch.cat((k1,p.mem[1][1],p.v[0]),-1),k2-k1
def guard(n,f,p,ends):
    xx=p.x;ii=gpu(range(len(xx)));ref=f(n,xx);sham=p.suffix({3:p.mem[3]})
    altered=torch.where(torch.arange(xx.size(1),device='cuda')[None,:]>ends[:,None],(xx+811)%50000,xx)
    b=f(n,altered)
    err=[(ref-p.true).abs().max().item(),(sham-p.true).abs().max().item(),(b[ii,ends]-ref[ii,ends]).abs().max().item()]
    print('replay/sham/future',err,flush=True);assert max(err)<1e-4
def extract(n,f,split):
    ds=rows(split);x=[enc(z['text']) for z in ds];output=[]
    for st in range(0,len(x),96):
        part=x[st:st+96];ln=gpu([len(r) for r in part]);u=max(map(len,part));u+=u%2
        inp=gpu([r+[50256]*(u-len(r)) for r in part])
        p=Replay(n,inp)
        if st==0:guard(n,f,p,ln//2)
        a,b=pack(p);a=a.transpose(1,2);b=b.transpose(1,2)
        mask=torch.arange(u,device='cuda')[None]<ln[:,None]
        output.append(torch.cat([a,b],-1)[mask])
        del p
    data=torch.cat(output,0).transpose(0,1).contiguous()
    meta=np.repeat(np.array([[z['id'],z['w'],z['t']] for z in ds]),list(map(len,x)),axis=0)
    print(split,data.shape)
    return data,meta
def mlp():return torch.nn.Sequential(torch.nn.Linear(384,128),torch.nn.GELU(),torch.nn.Linear(128,128)).cuda()
def basis(z):
    x=z.double();x=x-x.mean(1,keepdim=True)
    w,u=torch.linalg.eigh(x.transpose(1,2)@x)
    return u.flip(2).float(),(w.flip(1)/w.sum(1,keepdim=True)).float()
def pj(x,u):return x@u@u.transpose(-1,-2)
def flat(x):return x.transpose(0,1).contiguous().view(4,-1,x.size(-1))
def main():
    n,f=start()
    a,h=extract(n,f,'base');a=a[:,:,:128]
    temp,ix=extract(n,f,'fit')
    x,y=temp[:,:,:384],temp[:,:,384:]
    U,S=basis(a)
    groups=[h[:,1]==0,h[:,1]==1,h[:,2]<4,h[:,2]>=4]
    ss=[basis(a[:,g])[0][:,:,:8] for g in groups]
    # Rows are tokens. The two sets under comparison have different token counts.
    geo=[];rand=torch.linalg.qr(torch.randn(3,4,128,32,device='cuda')).Q
    for i in range(4):
        d={'head':i}
        for k,(u,v) in zip(('style','subject'),[(ss[0],ss[1]),(ss[2],ss[3])]):
            d[k]=((u[i].T@v[i])**2).sum().item()/8
        for r in [4,8,16,32]:d['energy'+str(r)]=S[i,:r].sum().item()
        for j,g in enumerate(groups[2:]):
            b=a[i,g].double();b-=b.mean(0)
            d['xfer'+str(j)]=float((b@ss[3-j][i].double()).square().sum()/b.square().sum())
        geo.append(d)
    csvout('geometry',geo)
    mu=x.mean(1,keepdim=True);sd=x.std(1,keepdim=True).clamp_min(1e-5)
    z=(x-mu)/sd
    bias=y.mean(1,keepdim=True);zc=z.double().transpose(1,2)
    ridge=torch.linalg.solve(zc@z.double()+.001*z.shape[1]*torch.eye(384,device='cuda'),zc@(y-bias).double()).float()
    buf={'U':U,'S':S,'rnd':rand,'mu':mu,'sd':sd,'bias':bias,'ridge':ridge}
    meter=[]
    with torch.enable_grad():
        for j in range(4):
            net=mlp();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
            for ep in range(20):
                total=0
                for ids in torch.randperm(z.shape[1],device='cuda').split(512):
                    opt.zero_grad(set_to_none=True)
                    pred=net(z[j,ids]);err=F.mse_loss(pred,y[j,ids])
                    err.backward();opt.step();total+=err.item()*len(ids)
                meter.append(dict(head=j,epoch=ep+1,train_mse=total/z.shape[1]))
            buf[str(j)]=net.state_dict()
    csvout('training',meter)
    torch.save(buf,W/'fit.pt')
    print('fit ok',sha(W/'fit.pt'),torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':main()
