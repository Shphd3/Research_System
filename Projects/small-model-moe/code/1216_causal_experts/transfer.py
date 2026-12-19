"""Conditional transformations of a predicted distribution. No domain or answer IDs."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from expert import Predictor,ARMS

def create(arm,**kw):
    if arm.startswith(('write00_','write20_','write50_')):
        # Ablation: change a single initial slope, with no additional randomness.
        name,sub=arm.split('_',1)
        model=create(sub,**kw)
        coeff=getattr(model,'query_write_a',None)
        if coeff is None:coeff=getattr(model,'feature_write_a',None)
        if not isinstance(coeff,nn.Parameter) or coeff.numel()!=1:raise ValueError('Requires a single learned salience parameter')
        with torch.no_grad():coeff.fill_(int(name[-2:])/100.)
        return model
    if arm.startswith('delta_'):
        from residual_branch import ResidualBranch
        return ResidualBranch(arm,**kw)
    if arm.startswith('spectrum_'):
        from gradient_spectrum import parse,attach
        cfg=parse(arm)
        return attach(create(cfg['base'],**kw),cfg)
    if arm.startswith('matchup_'):
        from align_loss import parse
        return create(parse(arm)['arm'],**kw)
    if arm.startswith('coach_'):
        from coach import parse
        return create(parse(arm)['arm'],**kw)
    if arm.startswith('aligned_'):
        from matched import aligned
        return aligned(arm,**kw)
    if arm.startswith('combined_'):
        from combined_memory import CombinedMemory
        return CombinedMemory(arm,**kw)
    if arm.startswith('preview_'):
        from preview_heads import cls_for
        return cls_for(arm)(arm,**kw)
    if arm.startswith('persist_'):
        from persistent_features import PersistentFeatures
        return PersistentFeatures(arm,**kw)
    if arm.startswith('fitmem_'):
        from regression_memory import RegressionMemory
        return RegressionMemory(arm,**kw)
    if arm.startswith('recall_'):
        from recall import Recall
        return Recall(arm,**kw)
    if arm.startswith('predictive_'):
        from predictive_memory import PredictiveMemory
        return PredictiveMemory(arm,**kw)
    if arm.startswith('assoc_'):
        from associative import Associative
        return Associative(arm,**kw)
    if arm.startswith('lean_'):
        from lean_memory import LeanMemory
        return LeanMemory(arm,**kw)
    if arm.startswith(('fair_','grouped_')):
        from matched import build
        return build(arm,**kw)
    if arm.startswith("feature_"):
        from feature_memory import FeatureMemory
        return FeatureMemory(arm,**kw)
    if arm.startswith("depth_"):
        from depth import Deeper
        return Deeper(arm,**kw)
    if arm.startswith("registers_"):
        from register_memory import RegisterMemory
        return RegisterMemory(arm,**kw)
    if arm.startswith(("nonlinear_","average_")):
        from operator_controls import SharedOperator
        return SharedOperator(arm,**kw)
    if arm.startswith("onefn_"):
        from innovation_controls import OneFunction
        return OneFunction(arm,**kw)
    if arm.startswith("fork_"):
        from fork_operator import ForkOperator
        from branch_growth import install_fork
        return install_fork(ForkOperator(arm,**kw))
    if arm.startswith("cond_"):
        from conditional_basis import ConditionalBasis
        return ConditionalBasis(arm,**kw)
    if arm.startswith("refiner_"):
        from tree_readout import TreeReadout
        return TreeReadout(arm,**kw)
    if arm.startswith('book_'):
        from route_dictionary import DictionaryRoute
        return DictionaryRoute(arm,**kw)
    if arm.startswith("contrast_"):
        from contrast_route import ContrastRoute
        return ContrastRoute(arm,**kw)
    if arm.startswith("innov_"):
        from innovation import Innovation
        return Innovation(arm,**kw)
    if arm.startswith("binding_"):
        from binding_operator import BindingOperator
        return BindingOperator(arm,**kw)
    if arm.startswith("basis_") and arm.count('_')==8:
        from basis_operator import BasisOperator
        return BasisOperator(arm,**kw)
    if arm.startswith("operator_"):
        from operator_memory import OperatorMemory
        return OperatorMemory(arm,**kw)
    if arm.startswith("queries_"):
        from queries import Queries
        if arm.startswith(('queries_plus_', 'queries_minus_')):
            # Initial sign only. Both parameters remain trainable.
            init=arm.split('_')[1]
            m=Queries(arm.replace('_'+init+'_','_sig_',1),**kw)
            with torch.no_grad():m.query_write_a.fill_(.2 if init=='plus' else -.2)
            m.arm=arm
            return m
        return Queries(arm,**kw)
    if arm.startswith("adaptive_"):
        from adaptive import Adaptive
        return Adaptive(arm,**kw)
    if arm.startswith("salient_"):
        from salient import Salient
        return Salient(arm,**kw)
    if arm.startswith('study_'):
        from study import Study
        return Study(arm,**kw)
    if arm.startswith('hybrid_'):
        from hybrid import Hybrid
        return Hybrid(arm,**kw)
    if arm.startswith(('length_','const_')):
        from restricted import Restricted
        return Restricted(arm,**kw)
    if arm.startswith('risk_'):
        from risk import parse
        return create(parse(arm)[2],**kw)
    if arm.startswith('switch_'):
        from switch import Switch
        return Switch(arm,**kw)
    if arm.startswith('intra_'):
        from internal import Internal
        return Internal(arm,**kw)
    if arm.startswith('lex_'):
        from lexicon import Lexicon
        if arm.startswith('lex_small'):
            model=Lexicon(arm.replace('lex_small','lex_r'),**kw)
            # Reciprocal powers of two leave the initial table unchanged in FP32.
            with torch.no_grad():
                model.lex_code.div_(32.)
                model.lex_proj.weight.mul_(32.)
            model.arm=arm
            return model
        return Lexicon(arm,**kw)
    if arm.startswith('basis_'):
        from basis import Basis
        return Basis(arm,**kw)
    if arm.startswith('agree_'):
        from agreement import Compatibility
        model=create(arm[6:],**kw)
        assert model.parts==1
        model.compatibility=Compatibility()
        model.arm=arm
        return model
    if arm=='cplm':
        from prediction import CopyPaste
        return CopyPaste(arm,**kw)
    if arm.startswith(('tilt_','factor_')):
        from prediction import Vocabulary
        return Vocabulary(arm,**kw)
    if arm.startswith('ffn_'):
        from standard import Standard
        return Standard(arm,**kw)
    if arm.startswith('dual_'):
        from separate import Separate
        return Separate(arm,**kw)
    if arm.startswith("join_"):
        from joint import Joint
        return Joint(arm,**kw)
    if '+' in arm:
        from budget import Budget
        return Budget(arm,**kw)
    if arm in ARMS:return Predictor(arm,**kw)
    return Transfer(arm,**kw)

class Transfer(Predictor):
    def __init__(self,arm,**kw):
        super().__init__('dense',**kw)
        self.arm=arm
        opts=arm.split('_')
        kind=opts[0]
        assert kind in ('short','table','latent','vector','edit'),kind
        self.kind=kind
        self.use_short='full' not in opts
        if self.use_short:
            for block in self.blocks:block.attn.lookback=4
        if kind=='short':return
        E=int(opts[1]);self.parts=E
        self.common_chance=next((int(x[4:])/100 for x in opts if x.startswith('drop')),0.)
        self.centered=('center' in opts or 'fast' in opts or 'flat' in opts)
        self.decay=.1 if 'fast' in opts else (.02 if 'center' in opts else 0.)
        if self.centered:
            self.register_buffer('reference',torch.full((E+1,),1/(E+1)))
        self.pool_only='pool' in opts
        if not self.pool_only:
            self.local_gate=nn.Linear(self.dim,E+1)
            with torch.no_grad():
                self.local_gate.weight.normal_(std=.01)
                self.local_gate.bias.zero_()
                self.local_gate.bias[0]=2+math.log(E)
        self.context_gate=nn.Linear(self.dim,E+1,bias=False)
        self.historical='nolag' not in opts
        self.only_context='context' in opts
        self.detach_prior='stop' in opts
        V=self.vocab
        if kind=='table':
            assert V<=1024
            self.tmat=nn.Parameter(torch.randn(E,V,V)*.02)
        elif kind in ('latent','edit'):
            K=next((int(x[1:]) for x in opts if x.startswith('k')),16)
            self.compress=nn.Parameter(torch.randn(V,K)*.04)
            self.tmat=nn.Parameter(torch.randn(E,K,V)*.02)
        elif kind=='vector':
            self.rank=next((int(x[1:]) for x in opts if x.startswith('r') and x[1:].isdigit()),self.rank)
            self.proj=nn.Linear(self.dim,self.rank,bias=False)
            self.changes=nn.Parameter(torch.randn(E,self.rank,self.dim)*.03)

    def route(self,x,h,disable):
        logits=(h.new_zeros(*h.shape[:2],self.parts+1) if self.pool_only else self.local_gate(h)).float()
        if self.historical and 'context' not in disable:
            evidence=self.context_gate(F.layer_norm(self.tok_emb(x),(self.dim,))).float()
            count=torch.arange(1,x.size(1)+1,device=x.device).float()
            pooled=torch.logcumsumexp(evidence,1)-count.log()[None,:,None]
            if self.only_context:logits=torch.cat((logits[:,:,:1],logits[:,:,1:].mean(-1,keepdim=True).expand_as(logits[:,:,1:])),2)
            logits=logits+pooled
        gate=logits.softmax(-1)
        if self.training and self.common_chance:
            reserve=torch.rand((len(x),1,1),device=x.device)<self.common_chance
            identity=torch.zeros_like(gate)
            identity[...,0]=1
            gate=torch.where(reserve,identity,gate)
        if 'rotate' in disable:gate=torch.cat((gate[...,:1],gate[...,1:].roll(1,-1)),dim=-1)
        if 'uniform' in disable:gate=torch.cat((gate[...,:1],gate[...,1:].mean(-1,keepdim=True).expand_as(gate[...,1:])),dim=-1)
        return gate

    def coefficients(self,gate):
        if not self.centered:return gate[...,1:]
        ref=self.reference.clone()
        if self.training and self.decay:
            # Uses only earlier updates at every current position.
            with torch.no_grad():self.reference.lerp_(gate.detach().mean((0,1)),self.decay)
        return gate[...,1:]-ref[1:]

    def predict(self,x,disable=()):
        h=self.encode(x)
        if not self.parts or 'memory' in disable:
            return self.lm_head(h).float().log_softmax(-1),None,None
        gate=self.route(x,h,disable)
        if self.kind=='vector':
            z=self.proj(h)
            changes=torch.einsum('btr,erd->bted',z,self.changes)
            h=h+(self.coefficients(gate).unsqueeze(-1)*changes).sum(-2)
            return self.lm_head(h).float().log_softmax(-1),None,None
        base=self.lm_head(h).float().log_softmax(-1)
        with torch.autocast(device_type=x.device.type,enabled=False):
            u=(base.detach() if self.detach_prior else base).exp()
            if self.kind in ('latent','edit'):u=u@(16*self.compress).softmax(-1)
            if self.kind=='edit':
                adjustment=(gate[...,1:,None]*u[:,:,None,:]).flatten(2) @ (16*self.tmat.flatten(0,1))
                return (base+adjustment).log_softmax(-1),None,None
            T=(16*self.tmat).softmax(-1)
        return base,gate,(u,T)

    @staticmethod
    def target(parts,x,y,details=False):
        base,gate,aux=parts
        if gate is None:return Predictor.target(parts,x,y,details)
        u,T=aux
        with torch.autocast(device_type=x.device.type,enabled=False):
            # Gather only columns needed by the loss. B x length x E x K
            # instead of normalizing a separate vocabulary per token and branch.
            selected=T.permute(2,0,1)[y]
            by=(selected*u[:,:,None,:]).sum(-1)
            first=base.gather(-1,y[...,None])
            indiv=torch.cat((first,by.clamp_min(1e-35).log()),-1)
            weighted=gate.clamp_min(1e-35).log()+indiv
            lp=torch.logsumexp(weighted,-1)
            if details:return lp,weighted.softmax(-1),indiv
            return lp

    @staticmethod
    def distribution(parts,x,pos=None):
        base,gate,aux=parts
        if gate is None:return Predictor.distribution(parts,x,pos)
        u,T=aux
        if pos is not None:
            i=torch.arange(len(x),device=x.device)
            base,gate,u=[a[i,pos][:,None] for a in (base,gate,u)]
        with torch.autocast(device_type=x.device.type,enabled=False):
            joint=(u[:,:,None,:]*gate[:,:,1:,None]).flatten(2)
            return gate[...,:1]*base.exp()+joint@T.flatten(0,1)
