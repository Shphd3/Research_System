from measure import *
def numerical():
    z=torch.randn(47,8,dtype=torch.double);d=torch.randn(47,32,dtype=torch.double)
    z[0]=0;d[-1]=0
    p=torch.randn(47,4,dtype=torch.double,requires_grad=True).softmax(-1);doc=torch.arange(47)//4
    a,info=pair(z,d,p,doc);b,_=pair(z,d,p,doc,block=7)
    g,h=(torch.autograd.grad(q,p)[0] for q in (a,b))
    mat=(d[:,:,None]*z[:,None,:]).flatten(1);ij=torch.where((doc[:,None]!=doc).triu(1))
    manual=(F.normalize(mat)@F.normalize(mat).T)[ij];v=-(manual*(p@p.T)[ij]).sum()/manual.abs().sum()
    u=torch.autograd.grad(v,p)[0]
    ref=(mat@mat.T)*(p@p.T)
    joint=(p[:,:,None]*mat[:,None]).flatten(1)
    e=max(float((a-b).abs().detach()),float((g-h).abs().max()),float((v-a).abs().detach()),float((u-g).abs().max()),float((joint@joint.T-ref).abs().max().detach()))
    assert e<1e-6 and pair(z,d,p,doc*0)[0].item()==0
    assert maskname(' J. Smith.\n','J. Smith') and not maskname(' J. Smith Jr.','J. Smith') and not maskname(' J. Smith','J. Smith')
    return e
def smoke(m):
    mock=load(V/'mock.json');rows=mock['examples']
    fs=[]
    for i in range(12):
        q=rows[i%2];year=['1996','1969'][i%2]
        title='Mock '+str(i)+' '+q['subject']
        s=q['sentence'].replace(q['subject'],title,1)
        fs.append(dict(fact=str(i),title=title,year=year,sentence=s,prefix=s.split('directed by')[0]+'directed by',answer=q['answer'],A=f'The {year} film {title} was directed by',B=f'Who directed the {year} film {title}?\nAnswer:'))
    seed=1200;tab=make_table(m,fs,seed)
    dump(OUT/'test_table.json',tab)
    web=mock['web'];stream=[]
    for k in range(4):
        docs=[encode(x['sentence']) for x in fs] if k%2==0 else []
        left=1024-sum(len(u)-1 for u in docs)
        for line in web[k*16:k*16+16]:
            if not left:break
            docs.append(line[:min(left,64)+1]);left-=len(docs[-1])-1
        gen(seed,'batch',k//2+1,1+k%2).shuffle(docs)
        stream.append(makebatch(m,docs,0 if k%2 else 12,tab))
    def arm(n):return Branch(m,n,seed,.0001,.0001,tab)
    with torch.no_grad():
        t=padded([encode(x['sentence']) for x in rows]);h=m.cache(t)
        pos,rot=m.rot(m.embed[t])
        pure=m.norm(m.run_layers(m.embed[t],m.layers,pos,rot))
        errors=[]
        for n in ['D','S','Same','Rnd','Ideal','L','P','G']:
            o,aux=forward(m,h,arm(n))
            r=F.linear(pure,m.embed);s=F.linear(o,m.embed)
            ce=lambda x:F.cross_entropy(x[:,:-1].flatten(0,1),t[:,1:].flatten())
            errors.append([(r-s).abs().max().item(),abs(ce(r).item()-ce(s).item())])
        assert all(a<1e-4 and b<1e-5 for a,b in errors),errors
        a=arm('G')
        orig,x=forward(m,h,a)
        cf=t.clone()
        for i,q in enumerate(rows):cf[i,len(encode(q['sentence'].split('directed by')[0]+'directed by')):]=7
        other,y=forward(m,m.cache(cf),arm('P'))
        gap=max((x['g'][i,:len(encode(q['sentence'].split('directed by')[0]+'directed by'))]-y['g'][i,:len(encode(q['sentence'].split('directed by')[0]+'directed by'))]).abs().max().item() for i,q in enumerate(rows))
        assert gap<1e-6 and torch.equal(x['g'],forward(m,h,arm('L'))[1]['g'])
        assert torch.equal(x['g'],forward(m,h.flip(0),a)[1]['g'].flip(0))
        rnd=torch.randn(128,1024,device='cuda');res=proj(rnd,m.u)
        idem=((res-proj(res,m.u)).norm()/res.norm()).item();assert idem<1e-4
        preds,_=greedy(m,questions(fs),a)
        for i,q in enumerate(questions(fs[:2])):
            tok0=encode(q['prompt'])
            logits=F.linear(forward(m,m.cache([tok0]),a)[0][:,-1],m.embed)
            assert preds[i]['generated'].startswith(decode([int(logits.argmax())]))
    e=numerical()
    dump(OUT/'preflight.json',dict(zero=errors,causal=gap,identity=idem,pair=e,mock=True))
    checks=[]
    for n in ['D','S','Ideal','Rnd','Same','L','P','G']:
        a=arm(n);path=OUT/n;log=Log(path)
        (path/'checkpoints').mkdir(exist_ok=True)
        history=[]
        for k,b in enumerate(stream,1):
            h,y,v,hits=b
            result=update(a,(h,y,v,hits if a.manual else []),k)
            if a.learn and k==1:assert result['taskgrad']==0
            log.record(a,result);history.append(result)
            if k in (2,4):save_state(path/f'checkpoints/{k}.pt',a.state(k))
        log.close();dump(path/'events.json',history)
        new=arm(n);k=new.restore(path/'checkpoints/2.pt')
        for i in range(k+1,5):
            h,y,v,hits=stream[i-1];r=update(new,(h,y,v,hits if a.manual else []),i)
            for j in ['lm','loss','hits','calls','load','top2']:
                assert r.get(j)==history[i-1].get(j),(n,i,j,r.get(j),history[i-1].get(j))
        assert torch.equal(new.D,a.D) and torch.equal(new.B,a.B)
        for (_,d),(_,f) in zip(new.opt.state.items(),a.opt.state.items()):
            for key in d:assert torch.equal(d[key],f[key])
        checks.append(dict(arm=n,resumed=[2,4],finite=check_events(path,4,4096),last=r))
        print('pass',n,r['lm'],flush=True)
    dump(OUT/'smoke.json',dict(passed=True,checks=checks,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    mode=sys.argv[1];m=init()
    if mode=='smoke':smoke(m)
    elif mode=='entry':eligible(m,'fit')
    elif mode=='locked':eligible(m,'eval')
    else:
        from train import run
        run(m,mode)
