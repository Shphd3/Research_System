"""Training-only native Q/K/V target geometry. The deployed decoder has no hooks."""
import torch
import torch.nn.functional as F

from micro_panel import E03
from micro_model import WIDTH,HEAD_DIM,heads


class BindingTeacher:
    def __init__(self,model,keys):
        self.model=model
        self.ids=torch.as_tensor(sorted(set(int(i) for i in keys if i)),device=model.embed.weight.device)
        self.mapping=torch.full((len(model.embed.weight),),-1,dtype=torch.long,device=self.ids.device)
        self.mapping[self.ids]=torch.arange(len(self.ids),device=self.ids.device)
        # Initial tied word vectors define the reversible lexical code, using training tokens only.
        self.code=F.normalize(model.embed.weight[self.ids].detach().float(),dim=-1)*8.
        self.entity_code=F.normalize(self.code[:,:24],dim=-1)*24**.5
        had=torch.ones(1,1,device=self.ids.device)
        for _ in range(3):had=torch.cat([torch.cat([had,had],1),torch.cat([had,-had],1)],0)
        self.types=had
        self.signals={};self.handles=[]

    def typed(self,who,kind):
        entity=self.entity_code[who]*3.0;relation=self.types[kind]*3.15
        return F.pad(torch.cat([entity,relation],-1),(32,0))

    @staticmethod
    def alignment(x,t):
        return F.smooth_l1_loss(x.float(),t.float(),beta=.75)

    def lexical_ce(self,key,index):
        return F.cross_entropy((F.normalize(key.float(),dim=-1)@F.normalize(self.code).T)*18.,index)

    def typed_objective(self,x,who,kind):
        word=x.float()[:,32:56];rel=x.float()[:,56:]
        word_ce=F.cross_entropy((F.normalize(word)@F.normalize(self.entity_code).T)*18.,who)
        type_ce=F.cross_entropy((F.normalize(rel)@F.normalize(self.types).T)*14.,kind)
        return word_ce+type_ce+.25*self.alignment(x,self.typed(who,kind))

    def prepare(self,ids,pos,sup,extra,mix):
        self.remove();self.signals={}
        m=self.model;device=ids.device;length=ids.shape[1]
        row=torch.arange(len(ids),device=device)[:,None].expand_as(sup['bindings'][:,:,0])
        valid=sup['bindings'][:,:,0]>=0;br=row[valid];dest=sup['bindings'][:,:,0][valid];src=sup['bindings'][:,:,1][valid]
        labels=extra['binding_labels'][valid];who=self.mapping[labels[:,0]];kind=labels[:,1];what=self.mapping[labels[:,2]]
        ar=torch.arange(len(ids),device=device)[:,None].expand_as(pos).reshape(-1)
        query=pos.flatten();ask=self.mapping[extra['query_lex'].flatten()];qtype=extra['query_type'].flatten()
        anchors=sup['anchors'].flatten();source=sup['evidence'].flatten()
        assert torch.all(who>=0) and torch.all(what>=0) and torch.all(ask>=0)
        def owner_hook(which,h,rr,ss,labels_):
            def hook(module,args,out):
                v=out.view(*out.shape[:2],3,4,HEAD_DIM)[:,:,2,h]
                sample=v[rr,ss].float();targets=self.code[labels_]
                self.signals[which]=self.lexical_ce(sample,labels_)+.25*self.alignment(sample,targets)
            return hook
        self.handles.append(m.layers[1].qkv.register_forward_hook(owner_hook('binding_owner_v',0,br,src,who)))
        self.handles.append(m.layers[2].qkv.register_forward_hook(owner_hook('query_owner_v',1,ar,anchors,ask)))
        def lex_read(x,labels_):
            projected=m.out_proj(m.final_norm(x))
            with torch.autocast(device.type,enabled=False):
                logits=projected.float()@m.embed.weight[self.ids].float().T
                return F.cross_entropy(logits,labels_), (logits.argmax(-1)==labels_).float().mean()
        def supervise_qkv(module,args,out):
            raw=out.view(*out.shape[:2],3,4,HEAD_DIM);q,k,v=raw[:,:,:,2].unbind(2)
            q_at=q[ar,query];k_at=k[br,dest];v_at=v[br,dest]
            self.signals['lexical_q']=self.typed_objective(q_at,ask,qtype)
            self.signals['lexical_k']=self.typed_objective(k_at,who,kind)
            self.signals['lexical_v']=self.lexical_ce(v_at,what)+.25*self.alignment(v_at,self.code[what])
            role_q=self.typed(ask,qtype);role_k=self.typed(who,kind)
            eligible=torch.zeros(k.shape[:2],device=device,dtype=torch.bool);eligible[br,dest]=True
            self.signals['other_k']=k[~eligible].float().square().mean()
            with torch.autocast(device.type,enabled=False):
                rq=m.rope(q.float()[:,None],torch.arange(length,device=device))[:,0]
                rk=m.rope(k.float()[:,None],torch.arange(length,device=device))[:,0]
                score=(rq[ar,query][:,None]@rk[ar].transpose(1,2))[:,0]/8
                score.masked_fill_(torch.arange(length,device=device)[None]>query[:,None],-1e8)
                self.signals['native_pointer']=F.cross_entropy(score,source)
                self.signals['pointer_accuracy']=(score.argmax(-1)==source).float().mean().detach()
            write=F.linear(v_at,m.layers[4].o.weight[:,128:192]);lex,acc=lex_read(write,what)
            self.signals['native_value_readout']=lex;self.signals['value_accuracy']=acc.detach()
            # Early scaffolding is restricted to this native head. Evaluation never registers this hook.
            if not mix:return None
            alt=raw.clone()
            qnew=q_at.to(torch.float32).lerp(role_q,mix);knew=k_at.float().lerp(role_k,mix);vnew=v_at.float().lerp(self.code[what],mix)
            alt[:,:,1,2]=k*(1-mix);alt[ar,query,0,2]=qnew.to(alt.dtype)
            alt[br,dest,1,2]=knew.to(alt.dtype);alt[br,dest,2,2]=vnew.to(alt.dtype)
            return alt.reshape_as(out)
        self.handles.append(m.layers[4].qkv.register_forward_hook(supervise_qkv))

    def remove(self):
        for handle in self.handles:handle.remove()
        self.handles=[]


WEIGHTS={'fact_binding':.35,'query_anchor':.35,'gold_evidence':.1,'binding_owner_v':.50,'query_owner_v':.50,
         'lexical_q':1.0,'lexical_k':1.0,'lexical_v':.65,'other_k':.03,'native_pointer':1.25,'native_value_readout':.8}


def schedule(step):
    level='minimal' if step<=250 else 'short' if step<=500 else 'medium' if step<=800 else 'full'
    mix=.90 if step<=100 else .9-(step-100)*.45/400 if step<=500 else max(0.,.45-(step-500)*.45/500)
    weight=1.0 if step<=1500 else max(0.,1-(step-1500)/350)
    return level,mix,weight
