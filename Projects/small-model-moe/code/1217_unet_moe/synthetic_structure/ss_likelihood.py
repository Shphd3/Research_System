"""Learn two routers and a predictive transition by supervised marginal likelihood.

The model never sees task age, p/g, block IDs, data generation probabilities, y0
or the true class-specific transformation. Matrix normalisation is optional.
"""
import torch
import torch.nn.functional as F
from ss_model import Head
from ss_group import ARMS as GROUP

ARMS = ('parallel_prob','serial_prob','serial_sink','serial_guard','average_sink','average_prob','pause','attenuate','pause_shared','pause_child','serial_kl','serial_l2','serial_temp','pause_kl',
        'serial_t4','pause_t4','serial_safe','pause_safe','serial_cap','pause_cap','serial_cap_stop','serial_t4_stop')+GROUP


def expert(x,w1,w2):
    h = torch.bmm(x[None].expand(len(w1),-1,-1),w1)
    return torch.bmm(F.gelu(h),w2)


def normalise(x):
    return F.layer_norm(x,(x.shape[-1],))


def transition(logits, doubly):
    # The row is a distribution over output words, given the previous one.
    v = logits.softmax(-1)
    if doubly:
        for _ in range(4):
            v = v / v.sum(-2,keepdim=True).clamp_min(1e-8)
            v = v / v.sum(-1,keepdim=True).clamp_min(1e-8)
    return v


class Marginal(Head):
    def __init__(self,mode):
        super().__init__('flat')
        assert mode in ARMS
        self.mode = mode

    def budget(self):
        # Include matrix products in the readout and both routing stages.
        b = super().budget()
        pair = self.bank.w1[0].numel()+self.bank.w2[0].numel()
        head = self.pred.weight.numel()
        prefix = self.read.weight.numel()+b['router_mac']
        # Four independent distributions and the scalar products for their mixture.
        base = prefix+4*(pair+head)+2*4*16
        if self.mode=='parallel_prob':
            both = base+4*(pair+head)
            hard = prefix+2*(pair+head)
            cached = both
        else:
            # Compute K=4 transforms on 16 prototypes once per forward.
            # Derive each row from a learned prototype, never from a supplied table.
            batch = 128
            cached = base+4*16*16
            both = cached + (4*16*(pair+head))//batch
            if self.mode=='attenuate' or self.mode.startswith('pause'):
                both += 4*16*16
            hard = prefix+pair+head+16*16
        b.update(linear_mac_if_sparse=hard,linear_mac_executed=both,
                 cached_soft_mac=cached,training_batch=128,active_train_width=512)
        if self.mode in {'average_sink','average_prob'}:
            b['linear_mac_if_sparse']+=3*(pair+head)
        if self.mode in GROUP:
            b['linear_mac_executed'] += 2*20*16+4*4*16*(2 if self.mode.startswith('pause') else 1)
        return b

    def matrix(self):
        k = self.bank
        prototypes = normalise(self.pred.weight.detach())
        x = expert(prototypes,k.w1[4:],k.w2[4:])
        if '_stop' in self.mode:
            change = F.linear(x,self.pred.weight.detach())
        else:
            change = self.pred(x)
        if '_t4' in self.mode:
            change = change * .25
        elif '_safe' in self.mode or '_cap' in self.mode:
            std = change.std(-1,keepdim=True,unbiased=False)
            change = change/std.clamp_min(1.)
        return transition(change,self.mode in {'serial_sink','serial_guard','average_sink'})

    @torch.no_grad()
    def snapshot(self):
        if self.mode=='parallel_prob': return {}
        return dict(change=self.matrix().cpu().numpy())

    def forward(self,prefix,name):
        k = self.bank
        x = normalise(self.read(prefix))
        z = normalise(self.words(name))
        scores = k.router(z).reshape(-1,2,4)
        # Trainable direct-versus-transformed probabilities, one per child.
        direct = torch.sigmoid(1.+2*k.refine(z))
        if self.mode=='pause_shared':
            direct = direct.mean(1,keepdim=True).expand(-1,4)
        if '_cap' in self.mode:
            # Limit excessive certainty while retaining the same argmax.
            scaled = scores*4
            gate_scale = scaled.std(-1,keepdim=True,unbiased=False)
            soft = (scaled/gate_scale.clamp_min(2.)*2).softmax(-1)
        elif self.mode=='serial_temp':
            soft = torch.stack([(scores[:,0]*2).softmax(-1),(scores[:,1]*4).softmax(-1)],dim=1)
        else:
            soft = (scores*4).softmax(-1)
        chosen = scores.argmax(-1)
        hard = F.one_hot(chosen,4).float()
        loads = hard.mean(0)
        aux = 4*(loads*soft.mean(0)).sum(-1).mean()
        if self.mode in {'serial_kl','pause_kl','serial_l2'}:
            m = soft.mean(0)
            if self.mode=='serial_l2':
                first = 4*m[0].square().sum()
            else:
                first = -(4*m[0].clamp_min(1.e-10)).log().mean()
            aux = .5*(first+4*torch.dot(loads[1],m[1]))
        par = self.pred(normalise(x+expert(x,k.w1[:4],k.w2[:4]))).softmax(-1)
        if self.mode=='parallel_prob':
            child = self.pred(normalise(x+expert(x,k.w1[4:],k.w2[4:]))).softmax(-1)
        else:
            R = self.matrix()
        def marginal(route):
            old = (route[:,0,:,None]*par.transpose(0,1)).sum(1)
            if self.mode=='parallel_prob':
                new = child.transpose(0,1)
            else:
                if self.mode=='serial_guard': feed = old.detach()
                elif self.mode in {'average_sink','average_prob'}: feed = par.mean(0)
                else: feed = old
                if self.training and (self.mode=='attenuate' or self.mode.startswith('pause')):
                    # Alter only credit to the transition. The early expert still
                    # gets the ordinary likelihood gradient through the mixture.
                    prior = (feed[None]@R.detach()).transpose(0,1)
                    transition_signal = (feed.detach()[None]@R).transpose(0,1)
                    if self.mode=='attenuate':
                        strength = (1-direct.detach()).square()
                    else:
                        strength = (direct.detach()<.5).to(prior.dtype)
                    new = prior + strength.unsqueeze(-1)*(transition_signal-transition_signal.detach())
                    if self.mode=='pause_child':
                        # Third control: suppress transition evidence for the
                        # parent when the child explicitly requests a rewrite.
                        old_grad = prior-prior.detach()
                        new = new-strength.unsqueeze(-1)*old_grad
                else:
                    new = (feed[None]@R).transpose(0,1)
            blend = direct[:,:,None]*old[:,None]+(1-direct[:,:,None])*new
            return (route[:,1,:,None]*blend).sum(1).clamp_min(1e-10).log()
        o = dict(logits=marginal(soft),weights=.5*hard.flatten(1),aux=aux,loads=.5*loads.flatten())
        if self.mode in GROUP:
            o['signals'] = soft,par,R,direct
        if not self.training:
            o.update(hard_logits=marginal(hard),soft_routes=soft.flatten(1),direct=(direct*soft[:,1]).sum(-1))
        return o

