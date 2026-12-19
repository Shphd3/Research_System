"""Change FFN routing while keeping the predictive head identical across arms."""
from fair_layers import FairLayers
from growth import init_growth
from expert import Predictor

def aligned(arm,**kw):
    """Initialize all FFN additions exactly as for standard Top-2 with dense readout."""
    import torch
    assert arm.startswith('aligned_')
    with torch.random.fork_rng(devices=[]):
        Predictor('dense',**kw)
        router_state=torch.get_rng_state()
    m=build(arm[len('aligned_'):],router_state=router_state,**kw)
    m.arm=arm
    return m

def build(arm,router_state=None,**kw):
    if arm.startswith('grouped_'):
        from grouped_layers import GroupedLayers
        prefix,groups,style,feature,balance,weight,head=arm.split('_',6)
        addon=GroupedLayers
        if style.startswith(('refine','direct','first')):
            from decision_layers import DecisionLayers
            addon=DecisionLayers
        elif style.startswith('mp'):
            from pursuit_layers import PursuitLayers
            addon=PursuitLayers
        elif style.startswith('fc'):
            from forecast_layers import ForecastLayers
            addon=ForecastLayers
    else:
        prefix,style,feature,balance,head=arm.split('_',4)
        assert prefix=='fair'
        addon=FairLayers
    allocation=None
    if head.startswith('allocation_'):
        _,name,strength,head=head.split('_',3)
        if strength not in ('25','50','75','100','125','150','200'):
            raise ValueError(arm)
        if not (head in ('pairedwidth','wider1504','dense','gridpast1') or
                head.startswith(('assoc_', 'operator_', 'study_', 'recall_', 'preview_', 'contrast_', 'combined_'))):
            raise ValueError(arm)
        allocation=(name,int(strength)/100.)
    discount=None
    if head.startswith('discount_'):
        _,name,initial,head=head.split('_',3)
        if not (head.startswith('assoc_select_') or head.startswith('study_select_1_')):
            raise ValueError(arm)
        if initial not in ('5','10','25','50','75','90','100'):
            raise ValueError(arm)
        discount=(name,int(initial)/100.)
    paired=head in ('pairedwidth','pairedwidth176')
    g176=head=='pairedwidth176'
    if paired:
        if prefix!='fair' or style!='top' or feature!='plain':raise ValueError(arm)
        head='dense'
    more=0
    if head.startswith('wider'):
        more=int(head[5:])
        assert style=='top' and feature=='plain'
        head='dense'
    if head.startswith('staged_'):
        from staged_memory import StagedMemory
        parent=StagedMemory
    elif head.startswith('evidence_'):
        from evidence_memory import EvidenceMemory
        parent=EvidenceMemory
    elif head.startswith('parallelmem_'):
        from parallel_memory import ParallelMemory
        parent=ParallelMemory
    elif head.startswith('channel_'):
        from channel_memory import ChannelMemory
        parent=ChannelMemory
    elif head.startswith('credit_'):
        from credit_memory import CreditedMemory
        parent=CreditedMemory
    elif head.startswith('combined_'):
        from combined_memory import CombinedMemory
        parent=CombinedMemory
    elif head.startswith('preview_'):
        from preview_heads import cls_for
        parent=cls_for(head)
    elif head.startswith('persist_'):
        from persistent_features import PersistentFeatures
        parent=PersistentFeatures
    elif head.startswith('fitmem_'):
        from regression_memory import RegressionMemory
        parent=RegressionMemory
    elif head.startswith('recall_'):
        from recall import Recall
        parent=Recall
    elif head.startswith('assoc_'):
        from associative import Associative
        parent=Associative
    elif head.startswith('lean_'):
        from lean_memory import LeanMemory
        parent=LeanMemory
    elif head.startswith('feature_'):
        from feature_memory import FeatureMemory
        parent=FeatureMemory
    elif head.startswith('predictive_'):
        from predictive_memory import PredictiveMemory
        parent=PredictiveMemory
    elif head.startswith('study_'):
        from study import Study
        parent=Study
    elif head.startswith(('nonlinear_','average_')):
        from operator_controls import SharedOperator
        parent=SharedOperator
    elif head.startswith('onefn_'):
        from innovation_controls import OneFunction
        parent=OneFunction
    elif head.startswith('fork_'):
        from fork_operator import ForkOperator
        parent=ForkOperator
    elif head.startswith('cond_'):
        from conditional_basis import ConditionalBasis
        parent=ConditionalBasis
    elif head.startswith('refiner_'):
        from tree_readout import TreeReadout
        parent=TreeReadout
    elif head.startswith('book_'):
        from route_dictionary import DictionaryRoute
        parent=DictionaryRoute
    elif head.startswith('contrast_'):
        from contrast_route import ContrastRoute
        parent=ContrastRoute
    elif head.startswith('innov_'):
        from innovation import Innovation
        parent=Innovation
    elif head.startswith('binding_'):
        from binding_operator import BindingOperator
        parent=BindingOperator
    elif head.startswith('basis_'):
        from basis_operator import BasisOperator
        parent=BasisOperator
    elif head.startswith('operator_'):
        from operator_memory import OperatorMemory
        parent=OperatorMemory
    elif head.startswith('registers_'):
        from register_memory import RegisterMemory
        parent=RegisterMemory
    elif head.startswith('queries_'):
        from queries import Queries
        parent=Queries
    else:parent=Predictor
    class Routed(addon,parent):
        pass
    mode='static' if style in ('parallel','top','chain') else style
    shape={'grow':'chain','replay':'chain','clock':'chain','flatgrow':'parallel',
           'flatreplay':'parallel','autotop':'top','topreplay':'top'}.get(style,style)
    if head.startswith('queries_plus_'):
        import torch
        m=Routed(head.replace('queries_plus_', 'queries_sig_', 1),**kw)
        with torch.no_grad():m.query_write_a.fill_(.2)
    else:m=Routed(head,**kw)
    if router_state is not None:
        import torch
        torch.set_rng_state(router_state)
    if prefix=='grouped':
        if hasattr(m,'install_decision'):setup=m.install_decision
        elif hasattr(m,'install_forecast'):setup=m.install_forecast
        else:setup=m.install_grouped
        setup(groups=int(groups),style=style,feature=feature,balance=balance,weight=weight)
    else:
        m.install_fair(style=shape,feature=feature,balance=balance)
        init_growth(m,mode)
    if paired:
        from paired_width import set_widths
        set_widths(m,g176=g176)
    if more:
        from compensate import widen_shared
        widen_shared(m,more)
    m.arm=arm
    if hasattr(m,'fork_live'):
        from branch_growth import install_fork
        install_fork(m)
    m.head_arm=head
    if discount is not None:
        from diagonal_route import DiagonalRoute
        m.discount=DiagonalRoute(m.dim,*discount)
    if allocation is not None:
        from novelty_mass import MassGate
        m.allocation=MassGate(m.dim,*allocation)
    return m
