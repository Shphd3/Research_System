"""Can a feature alphabet replace a vocabulary-sized intermediate distribution?"""
import torch,math
from ss_likelihood import Head,expert,normalise,F

class FeatureTransfer(Head):
    def __init__(self,mode):
        super().__init__('flat')
        assert mode in ('latent_soft','latent_sparse','latent_parallel','latent_cont')
        self.mode=mode

    def budget(self):
        b=super().budget()
        pair=self.bank.w1[0].numel()+self.bank.w2[0].numel()
        d=self.words.embedding_dim
        core=self.read.weight.numel()+b['router_mac']+self.pred.weight.numel()
        base=core+4*pair+2*4*d
        if self.mode in ('latent_cont','latent_parallel'):
            cached=both=base+4*pair
            hard=core+2*pair
        else:
            cached=base+4*d*d
            both=cached+4*d*pair//128
            hard=core+pair+d*d
        b.update(linear_mac_if_sparse=hard,linear_mac_executed=both,
            cached_soft_mac=cached,training_batch=128,active_train_width=512,alphabet=d)
        return b

    def forward(self,prefix,name):
        k=self.bank;d=self.words.embedding_dim
        x=normalise(self.read(prefix))
        z=normalise(self.words(name))
        scores=k.router(z).reshape(-1,2,4)
        direct=torch.sigmoid(1+2*k.refine(z))
        soft=F.softmax(4*scores,-1)
        hard=torch.zeros_like(soft).scatter_(2,scores.argmax(2,keepdim=True),1.)
        loads=hard.mean(0)
        aux=4*(loads*soft.mean(0)).sum(-1).mean()
        def code(u):
            s=normalise(u)
            if self.mode=='latent_cont':return s
            if self.mode=='latent_sparse':
                vals,ids=s.topk(8,dim=-1)
                return torch.zeros_like(s).scatter(-1,ids,(2*vals).softmax(-1))
            return (2*s).softmax(-1)
        par=code(x+expert(x,k.w1[:4],k.w2[:4]))
        if self.mode=='latent_parallel':
            child=code(x+expert(x,k.w1[4:],k.w2[4:]))
        elif self.mode!='latent_cont':
            proto=math.sqrt(d)*torch.eye(d,device=x.device,dtype=x.dtype)
            op=code(expert(proto,k.w1[4:],k.w2[4:]))
        def path(r):
            p=(r[:,0,:,None]*par.transpose(0,1)).sum(1)
            if self.mode=='latent_cont':
                transformed=normalise(expert(p,k.w1[4:],k.w2[4:])).transpose(0,1)
            elif self.mode=='latent_parallel':
                transformed=child.transpose(0,1)
            else:
                transformed=(p[None]@op).transpose(0,1)
            blend=direct[:,:,None]*p[:,None]+(1-direct[:,:,None])*transformed
            return self.pred(normalise((r[:,1,:,None]*blend).sum(1)))
        out=dict(logits=path(soft),weights=.5*hard.flatten(1),aux=aux,loads=.5*loads.flatten())
        if not self.training:
            out.update(hard_logits=path(hard),soft_routes=soft.flatten(1),direct=(direct*soft[:,1]).sum(-1))
        return out

