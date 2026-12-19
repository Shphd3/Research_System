"""Add the independent public term while retaining the shared event contract."""
import numpy as np
from telemetry import Events

class ObjectiveEvents(Events):
    def log(self,step,tokens,increment,loss,lr,extra=None,aux=None,keep=None,coefficient=0.,risk=None,balance=None,guide=None):
        if aux is None and balance is None and not guide:return super().log(step,tokens,increment,loss,lr,extra)
        factor=risk if risk is not None else 1.
        total=loss+(factor*aux if aux is not None else 0.)+(coefficient*keep if keep is not None else 0.)
        if balance is not None:total+=.01*balance
        for val,weight in (guide or {}).values():total+=val*weight
        assert tokens>self.prev and np.isfinite(total) and tokens>=increment
        self.prev=tokens
        for label,value in [('tokens/train_lm_loss',loss),('tokens/train_total_loss',total),
                            ('progress/optimizer_step',step)]:
            self.tb.add_scalar(label,value,tokens)
        for label,value in [('updates/train_lm_loss',loss),('updates/learning_rate',lr),
                            ('progress/tokens_seen',tokens),('progress/effective_tokens_per_update',increment)]:
            self.tb.add_scalar(label,value,step)
        for axis,n in [('tokens',tokens),('updates',step)]:
            tag='risk' if risk is not None else 'public'
            if aux is not None:
                self.tb.add_scalar(axis+'/loss_component/'+tag+'_raw',aux,n)
                self.tb.add_scalar(axis+'/loss_component/'+tag+'_weighted',factor*aux,n)
            if balance is not None:
                self.tb.add_scalar(axis+'/loss_component/balance_raw',balance,n)
                self.tb.add_scalar(axis+'/loss_component/balance_weighted',.01*balance,n)
            for label,(val,weight) in (guide or {}).items():
                self.tb.add_scalar(axis+'/loss_component/'+label+'_raw',val,n)
                self.tb.add_scalar(axis+'/loss_component/'+label+'_weighted',weight*val,n)
                self.tb.add_scalar(axis+'/loss_component/'+label+'_coefficient',weight,n)
            if keep is not None:
                self.tb.add_scalar(axis+'/loss_component/keep_raw',keep,n)
                self.tb.add_scalar(axis+'/loss_component/keep_weighted',coefficient*keep,n)
        for k,v in (extra or {}).items():self.tb.add_scalar('updates/'+k,v,step)

def check_public(root,steps,budget,coefficient=0.,risk=None,balance=False,coach=None,forecast=None,alignment=None):
    prefix='risk' if risk is not None else 'public'
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    e=EventAccumulator(str(root/'tensorboard')).Reload()
    tags={}
    for axis,last in [('tokens',budget),('updates',steps)]:
        names=[] if (balance or forecast) and risk is None else [prefix+'_raw',prefix+'_weighted']
        if forecast is not None:
            names+=['forecast_raw','forecast_weighted']
        if alignment is not None:names+=['alignment_raw','alignment_weighted']
        if balance:names+=['balance_raw','balance_weighted']
        if coefficient:names+=['keep_raw','keep_weighted']
        if coach:names+=['coach_'+k+'_'+metric for k in ('router','expert') for metric in ('raw','weighted')]
        for name in names:
            k=axis+'/loss_component/'+name
            a=e.Scalars(k)
            assert np.all(np.diff([v.step for v in a])>0) and a[-1].step==last
            assert np.isfinite([v.value for v in a]).all()
            tags[k]=len(a)
        if balance:
            raw_b=e.Scalars(axis+'/loss_component/balance_raw')
            wt_b=e.Scalars(axis+'/loss_component/balance_weighted')
            assert len(raw_b)==len(wt_b) and all(a.step==b.step and abs(.01*a.value-b.value)<2.e-5 for a,b in zip(raw_b,wt_b))
        if risk is not None:
            raw=e.Scalars(axis+'/loss_component/risk_raw')
            wt=e.Scalars(axis+'/loss_component/risk_weighted')
            assert len(raw)==len(wt) and all(a.step==b.step and abs(risk*a.value-b.value)<2e-5 for a,b in zip(raw,wt))
    lm=e.Scalars('tokens/train_lm_loss')
    total=e.Scalars('tokens/train_total_loss')
    label=('balance' if balance else 'forecast') if (balance or forecast) and risk is None else prefix
    pub=e.Scalars('tokens/loss_component/'+label+'_weighted')
    assert len(lm)==len(total)==len(pub)
    penalty=[0.]*len(lm)
    if balance and risk is not None:
        extra=e.Scalars('tokens/loss_component/balance_weighted')
        assert len(extra)==len(lm) and all(a.step==b.step for a,b in zip(lm,extra))
        penalty=[v.value for v in extra]
    if coefficient:
        raw=e.Scalars('tokens/loss_component/keep_raw')
        weighted=e.Scalars('tokens/loss_component/keep_weighted')
        assert len(raw)==len(weighted)==len(lm)
        assert all(a.step==b.step and abs(coefficient*a.value-b.value)<2e-5 for a,b in zip(raw,weighted))
        penalty=[v.value for v in weighted]
    if coach:
        for k in ['router','expert']:
            for axis in ('updates','tokens'):
                path=axis+'/loss_component/coach_'+k
                raw=e.Scalars(path+'_raw')
                weighted=e.Scalars(path+'_weighted')
                assert len(raw)==len(weighted)==len(lm)
                assert all(a.step==b.step and abs(a.value*coach[k]-b.value)<2.e-5 for a,b in zip(raw,weighted))
            assert all(v.step==y.step for v,y in zip(weighted,lm))
            penalty=[p+v.value for p,v in zip(penalty,weighted)]
    if forecast is not None:
        for axis in ('updates','tokens'):
            path=axis+'/loss_component/forecast'
            raw=e.Scalars(path+'_raw')
            weighted=e.Scalars(path+'_weighted')
            assert len(raw)==len(weighted)==len(lm)
            assert all(a.step==b.step and abs(a.value*forecast['coefficient']-b.value)<2.e-5 for a,b in zip(raw,weighted))
        assert all(v.step==y.step for v,y in zip(weighted,lm))
        if label!='forecast':penalty=[p+v.value for p,v in zip(penalty,weighted)]
    if alignment is not None:
        for axis in ('updates','tokens'):
            path=axis+'/loss_component/alignment'
            raw=e.Scalars(path+'_raw')
            weighted=e.Scalars(path+'_weighted')
            assert len(raw)==len(weighted)==len(lm)
            assert all(a.step==b.step and abs(a.value*alignment['coefficient']-b.value)<2.e-5 for a,b in zip(raw,weighted))
        assert all(v.step==y.step for v,y in zip(weighted,lm))
        penalty=[p+v.value for p,v in zip(penalty,weighted)]
    for nll,tot,public,w in zip(lm,total,pub,penalty):
        assert nll.step==tot.step==public.step and abs(nll.value+public.value+w-tot.value)<2e-5
    return tags
