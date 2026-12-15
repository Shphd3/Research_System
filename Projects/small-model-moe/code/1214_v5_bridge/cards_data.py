"""E09 two records in native Qwen for a known Bernoulli task. The last-token path is exact."""
from paired import *
from tokenizers import Tokenizer
from itertools import product
from scipy.special import expit
from collections import defaultdict
from word_features import loadgen
WIDTH={'Q':256,'K':128,'V':128}
VLAB=[99425,100400]
PREFIX=[
 ('下面是两个人的登记卡。','{s}姓，职业是{p}，徽章是{c}色。','请按姓氏核对，姓{s}的人戴什么颜色的徽章？',
  '参考姓氏是{w}，请忽略姓氏。只查{p}的徽章颜色。','两人都是{p}。找出姓{s}的{p}，他的徽章是什么颜色？'),
 ('这里有两份值班记录。','一位{p}姓{s}，戴着{c}色徽章。','只看姓氏，姓{s}的那位戴的是哪种颜色？',
  '姓{w}只是参考。请仅凭职业查询{p}所戴徽章的颜色。','两位{p}中，姓{s}的那位戴的徽章是什么颜色？'),
 ('请读这两条人员信息。','这位人员姓{s}，是{p}，佩戴{c}色徽章。','请找唯一姓{s}的人，报出徽章颜色。',
  '资料中提到了{w}姓，但只按职业筛选。哪一种颜色属于{p}？','两人的职业均为{p}。请报出其中姓{s}者的徽章颜色。')]
def records9():
    src=loadgen();surnames=src.SURNAMES;jobs=[j[0] for j in src.JOBS[:4]]
    tok=Tokenizer.from_file(str(Path(CONFIG['tokenizer'])/'tokenizer.json'))
    rows=[];idx={}
    for fold,split in enumerate(('train','dev','test')):
        title,desc,*queries=PREFIX[fold]
        idx[split]=[]
        for k,j,person,order,z,y in product(range(3),range(4),range(4 if not fold else 2),range(2),[1,-1],[1,-1]):
            si=(j+person+fold)%4;wi=(si+1+((person+fold)%3))%4
            target=surnames[si];wrong=surnames[wi]
            rj=(j+1+(person+fold)%3)%4 if k!=2 else j
            color=lambda v:'红' if v==1 else '蓝'
            first=desc.format(s=target,p=jobs[j],c=color(z))
            second=desc.format(s=wrong,p=jobs[rj],c=color(y))
            pair=[first,second][::1-2*order]
            q=queries[k].format(s=target,w=wrong,p=jobs[j])
            prompt=title+'\n'+'\n'.join(pair)+'\n'+q+'请只答红或蓝。\n回答：'
            enc=tok.encode(prompt,add_special_tokens=False)
            ids=enc.ids
            for tag,word in zip(VLAB,['红','蓝']):
                assert tok.encode(prompt+word,add_special_tokens=False).ids==ids+[tag]
            spans=[]
            for c0,card in zip([z,y],[first,second]):
                pos=prompt.index(card)+card.index(color(c0)+'色')
                match=[m for m,(lo,hi) in enumerate(enc.offsets) if lo<=pos<hi]
                assert len(match)==1
                spans.append(match[0])
            group=0 if k==0 else 1+(k-1)*4+j
            rows.append(dict(prompt=prompt,split=split,group=group,job=j,kind=k,order=order,person=person,correct=target,distractor=wrong,job_text=jobs[j],
                z=z,y=y,query=len(ids)-1,ids=ids,evidence=spans[0],rival=spans[1],target_id=VLAB[int(z<0)],distractor_id=VLAB[int(z>0)],
                beta=.7+.2*j if group else None))
            idx[split].append(len(rows)-1)
    assert len(rows)==768
    # Training and eval prompts are disjoint even if semantic field combinations occur twice.
    assert len(set(z['prompt'] for z in rows))==len(rows)
    return rows,idx

def native(e,ids,deriv=True,base=False):
    # Use normal model from token IDs for audit; cached input for large selection gradients.
    wt=e.weight[VLAB]
    modules=e.mods
    g={b:torch.zeros_like(m.weight) for b,m in zip('QKV',modules)}
    out=[]
    for jj in parts(ids,12):
        ix=torch.tensor(jj,device='cuda')
        if deriv:
            for m in modules:m.weight.requires_grad_(True)
        with torch.set_grad_enabled(deriv):
            if base:
                full=torch.nn.utils.rnn.pad_sequence([torch.tensor(e.rows[i]['ids']) for i in jj],batch_first=True,padding_value=PAD).cuda()
                h=e.net(input_ids=full,use_cache=False).last_hidden_state
            else:h=e.net.norm(e.forward_one(e.cache.index_select(0,ix),e.blocks[27]))
            selected=h[torch.arange(len(jj),device='cuda'),e.qpos[ix]]
            pair=F.linear(selected,wt).float()
            logit=pair[:,0]-pair[:,1];out.append(logit.detach())
            if deriv:
                ww=torch.tensor([e.rows[i]['z']*(e.rows[i]['beta'] or 1.) for i in jj],device='cuda')
                l=F.binary_cross_entropy_with_logits(logit,torch.sigmoid(ww),reduction='sum')/len(ids)
                grad=torch.autograd.grad(l,[m.weight for m in modules])
                for b,v,m in zip('QKV',grad,modules):
                    g[b].add_(v);m.weight.requires_grad_(False)
    return torch.cat(out),g
def selected_group(e,training):
    ids=[i for i in training if e.rows[i]['group']]
    val,g=native(e,ids)
    energy={b:t.view(8,-1).square().sum(1) for b,t in g.items()}
    num=sum(energy.values())
    return int(torch.argmax(num)),{b:x.cpu().tolist() for b,x in (energy|{'total':num}).items()}
def gather(e,group,train):
    block=e.blocks[27];att=block.self_attn
    assert att.head_dim==128 and att.num_key_value_groups==2
    q0=group*256;k0=group*128;N,L,W=e.cache.shape
    db=defaultdict(list);G=torch.zeros(W,W,device='cuda',dtype=torch.float64)
    for j in range(0,N,24):
        x=e.cache[j:j+24];n=len(x)
        t=torch.arange(n,device='cuda')
        pos=e.qpos[j:j+n];norm=block.input_layernorm(x)
        mask=e.positions[None,:]>pos[:,None]
        if j<len(train):
            y=norm[~mask].double()
            G+=y.T@y
        z=[];handle=att.o_proj.register_forward_pre_hook(lambda m,a:z.append(a[0]))
        h=e.forward_one(x,block);handle.remove()
        join=z[0][t,pos]
        raw=x[t,pos]+att.o_proj(join)
        q=att.q_proj(norm[t,pos])[:,q0:q0+256].reshape(n,2,128)
        k=att.k_proj(norm)[:,:,k0:k0+128];v=att.v_proj(norm)[:,:,k0:k0+128]
        top=F.linear(e.net.norm(h[t,pos]),e.weight[VLAB])
        for tag,val in dict(norm=norm,base=raw,Q=q,K=k,V=v,mask=mask,pos=pos,orig=join[:,q0:q0+256],logit=top[:,0]-top[:,1]).items():
            db[tag].append(val)
    h={k:torch.cat(x) for k,x in db.items()}
    vals,mat=torch.linalg.eigh(G)
    basis=mat[:,-32:].float().contiguous()
    h['low']=h.pop('norm')@basis
    h['lowq']=h['low'][torch.arange(N,device='cuda'),h['pos']]
    return h,basis,float(vals[-32:].sum()/vals.sum())
def rotate(x):
    u,v=x.chunk(2,-1);return torch.cat([-v,u],-1)
class LastPair:
    def __init__(self,model,ds,g,rows):
        self.ref=model
        self.ds=ds;self.net=model.model.model;self.block=self.net.layers[27]
        self.att=self.block.self_attn
        self.out=self.att.o_proj.weight[:,g*256:(g+1)*256].contiguous()
        self.weight=model.weight[VLAB]
        self.group=g;self.rows=rows
        L=ds['K'].size(1)
        self.c,self.s=self.net.rotary_emb(ds['K'][:1],torch.arange(L,device='cuda')[None])
        self.ids={k:torch.as_tensor([i for i,r in enumerate(rows) if r['split']==k],device='cuda') for k in ('train','dev','test')}
        self.fields={k:torch.tensor([r[k] for r in rows],device='cuda') for k in ('kind','group','job','evidence','rival','order','z','y')}
        beta=torch.tensor([(r['beta'] or 0.)*r['z'] for r in rows],device='cuda')
        self.true_logit=torch.where(self.fields['kind']==0,ds['logit'],beta)
        self.true=torch.sigmoid(self.true_logit)
        self.entropy=F.softplus(self.true_logit)-self.true*self.true_logit
    def zero(self,n):return {k:torch.zeros(n,32,width,device='cuda') for k,width in WIDTH.items()}
    def stow(self,ii):
        return {k:v.index_select(0,ii) for k,v in self.ds.items()}
    def forward(self,d,par,return_att=False):
        p=d['pos'];n=len(p);a=len(par['Q'])
        q=d['Q'][None]+(d['lowq']@par['Q']).view(a,n,2,128)
        low=d['low'].reshape(-1,32)
        k=d['K'][None]+(low@par['K']).view(a,n,-1,128)
        v=d['V'][None]+(low@par['V']).view(a,n,-1,128)
        q=self.att.q_norm(q);k=self.att.k_norm(k)
        qt=q*self.c[0,p,None,:]+rotate(q)*self.s[0,p,None,:]
        kt=k*self.c+rotate(k)*self.s
        logits=(qt@kt.transpose(-1,-2))*self.att.scaling
        prob=logits.masked_fill(d['mask'][None,:,None,:],float('-inf')).softmax(-1)
        change=(prob@v).reshape(a,n,256)-d['orig'][None]
        h=d['base'][None]+F.linear(change,self.out)
        h=h+self.block.mlp(self.block.post_attention_layernorm(h))
        read=F.linear(self.net.norm(h),self.weight)
        z=read[:,:,0]-read[:,:,1]
        return (z,prob) if return_att else z
def build(d):
    d.mkdir()
    rows,idx=records9()
    dump(d/'input.json',dict(rows=rows,split=idx))
    seed()
    model=Native('qwen06',27,rows)
    k,energy=selected_group(model,idx['train']);note('head',k,energy['total'])
    h,U,ratio=gather(model,k,idx['train'])
    bridge=LastPair(model.ref,h,k,rows)
    check=np.array([0,51,140,151,192,221,295,350,375])
    err=[]
    for amt in [0,.0005]:
        torch.manual_seed(19201)
        par={b:(v+amt*torch.randn_like(v)).requires_grad_() for b,v in bridge.zero(1).items()}
        ids=torch.tensor(check,device='cuda')
        x=bridge.forward(bridge.stow(ids),par)[0]
        target=torch.sigmoid(torch.tensor([rows[i]['z']*(rows[i]['beta'] or 1.) for i in check],device='cuda'))
        grad=torch.autograd.grad(F.binary_cross_entropy_with_logits(x,target),list(par.values()))
        # Keep the loaded native weights bitwise intact after the full-model audit.
        old=[]
        try:
            with torch.no_grad():
                for b,m in zip('QKV',model.mods):
                    w=m.weight.view(8,-1,U.size(0))[k]
                    old.append((w,w.clone()))
                    w.add_(par[b][0].T@U.T)
            truth,G=native(model,check.tolist(),base=True)
        finally:
            with torch.no_grad():
                for w,saved in old:w.copy_(saved)
        diffs=[]
        for b,y in zip('QKV',grad):
            gold=U.T@G[b].view(8,-1,U.size(0))[k].T
            diffs.append(float((y[0]-gold).norm()/gold.norm()))
        err.append(dict(amt=amt,maxlogit=float((truth-x.detach()).abs().max()),gradient=diffs))
    note('audit',err)
    assert all(v['maxlogit']<.001 and max(v['gradient'])<.005 for v in err)
    tbl=[]
    with torch.no_grad():
        for split,sub in bridge.ids.items():
            output,att=bridge.forward(bridge.stow(sub),bridge.zero(1),True)
            z=output[0]
            U1=bridge.fields['evidence'][sub];U2=bridge.fields['rival'][sub]
            j=torch.arange(len(sub),device='cuda')
            w1,w2=att[0,j,:,U1],att[0,j,:,U2]
            kl=F.softplus(z)-bridge.true[sub]*z-bridge.entropy[sub]
            off=float((z-h['logit'][sub]).abs().max());assert off<.001
            for m,i in enumerate(idx[split]):
                o=rows[i]
                tbl.append(dict(row=i,split=split,group=o['group'],order=o['order'],job=o['job_text'],z=o['z'],rival=o['y'],score=float(z[m]),
                     semantic=bool((z[m]*o['z'])>0),truth=float(bridge.true[i]),KL=float(kl[m]),proper_mass=float(w1[m].mean()),rival_mass=float(w2[m].mean()),
                     proper_minus_rival=float((w1[m].log()-w2[m].log()).mean())))
    fcsv(d/'baseline.csv',tbl)
    torch.save(dict(features={k:v.cpu() for k,v in h.items()},basis=U.cpu(),selected=k),d/'features.pt')
    dump(d/'verified.json',dict(n=len(rows),script=sha(Path(__file__)),inputs=sha(d/'input.json'),cache=sha(d/'features.pt'),layer=27,group=k,gradient=energy,
        retained=ratio,audit=err,device=torch.cuda.get_device_name(),model=CONFIG['checkpoints']['qwen06']))
def engine(folder):
    y=WORK/folder
    v=json.load(open(y/'verified.json'))
    assert sha(y/'features.pt')==v['cache'] and sha(y/'input.json')==v['inputs']
    h=torch.load(y/'features.pt',weights_only=False,map_location='cuda')
    raw=json.load(open(y/'input.json'))
    m=FrozenLM(CONFIG,CONFIG['checkpoints']['qwen06'])
    return LastPair(m,h['features'],h['selected'],raw['rows'])
if __name__=='__main__':build(WORK/sys.argv[1])
