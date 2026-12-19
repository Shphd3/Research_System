"""Training tensors and frozen intervention indices use separate paths."""
from ss_tasks import *
import torch
import torch.nn.functional as F


class Contents:
    def __init__(self,tag,record):
        reader = ROOT/'inputs/ss_reader'/f"w{record['lector']}.npz"
        with np.load(ROOT/'inputs'/tag/f"w{record['w']}.npz") as f:
            v = {k:f[k] for k in f.files}
        self.v = v
        self.record = record
        with np.load(reader) as f:
            for part in ('train','test'):
                names = v['names'][v[part+'_plan']]
                rows = v[part+'_rows']
                assert digest(rows,names)==record[part]
                assert np.array_equal(v[part+'_raw'],f['held' if part=='test' else 'raw'][rows])
                x = torch.from_numpy(f[part][rows]).cuda()
                z = torch.from_numpy(names).long().cuda()
                assert x.shape==(len(names),96)
                if part=='train':
                    self.train = [x.view(END,BATCH,-1),z.view(END,BATCH)]
                else:
                    self.test = [x,z]
        a = v['test_plan']
        x = v['test_raw']
        i = a>=4
        seen = v['allowed'][a-4,x]
        self.mask = {'old':~i,'seen':seen&i,'zero':(~seen)&i}
        for label,k in [('seen',True),('zero',False)]:
            for half,id in [('base',0),('modify',1)]:
                self.mask[label+'_'+half] = (seen==k)&i&(v['split'][x]==id)
        assert self.mask['old'].sum()==8192 and self.mask['seen'].sum()==6144
        assert self.mask['zero'].sum()==2048

    def targets(self,cell):
        v = self.v
        if 'role_'+cell in v:
            role = v['role_'+cell][v['test_plan'],v['test_raw']]
            for scope in ['seen','zero']:
                self.mask[scope+'_base'] = self.mask[scope]&(role==0)
                self.mask[scope+'_modify'] = self.mask[scope]&(role==1)
                assert self.mask[scope+'_base'].sum()*4==self.mask[scope].sum()
        ys = [v[cell][v[p+'_plan'],v[p+'_raw']] for p in ('train','test')]
        assert digest(ys[0])==self.record['targets'][cell]
        return [*self.train,torch.from_numpy(ys[0]).long().cuda().view(END,BATCH)],ys[1]


@torch.no_grad()
def evaluate(m, content, truth):
    m.eval()
    extra = []
    results = []
    for x,z in zip(*(v.split(4096) for v in content.test)):
        out = m(x,z)
        if 'hard_logits' in out:
            extra.append((out['hard_logits'],out['soft_routes'],out['direct']))
        top = out['weights'].float().topk(2,dim=-1)
        results.append((out['logits'],top.indices,top.values))
    logits,chosen,conf = [torch.cat(q) for q in zip(*results)]
    nll = F.cross_entropy(logits,torch.from_numpy(truth).long().cuda(),reduction='none')
    assert torch.isfinite(nll).all()
    assert torch.allclose(conf.sum(1), torch.ones_like(nll), atol=1.e-6)
    arrays = dict(pred=logits.argmax(-1).cpu().numpy().astype('u1'),nll=nll.cpu().numpy(),
                  choices=chosen.cpu().numpy().astype('u1'),confidence=conf[:,0].cpu().numpy().astype('f2'))
    if extra:
        hard,soft,direct = [torch.cat(q) for q in zip(*extra)]
        hce = F.cross_entropy(hard,torch.from_numpy(truth).long().cuda(),reduction='none')
        assert torch.isfinite(hce).all()
        arrays.update(hard_pred=hard.argmax(-1).cpu().numpy().astype('u1'),hard_nll=hce.cpu().numpy(),
                      soft_routes=soft.cpu().numpy().astype('f2'),direct=direct.cpu().numpy().astype('f2'))
    m.train()
    return arrays


def summarize(mask, outputs, y):
    summary = {}
    old = mask['old']
    for k,a in outputs.items():
        pred = a['pred']
        loss = a['nll']
        correct = pred==y
        o = summary[k] = {}
        for g,select in mask.items():
            if not select.any(): continue
            o[g] = float(correct[select].mean())
            o[g+'_nll'] = float(loss[select].mean())
            o[g+'_n'] = int(select.sum())
        # Preserve denominators. Recovered errors cannot conceal losses.
        for g,start in [('old','old'),('seen','x16'),('zero','x16')]:
            if g!='old' and k!='review': continue
            right = (outputs[start]['pred']==y)&mask[g]
            o[g+'_was_right'] = int(right.sum())
            o[g+'_lost'] = int((right&~correct).sum())
            if right.sum()>0:
                o[g+'_risk'] = float((right&~correct).sum()/right.sum())
        prev = (outputs['old']['pred'][old]==y[old]).reshape(-1,2).all(1)
        still = correct[old].reshape(-1,2).all(1)
        o.update(old_pair=float(still.mean()),old_pair_was_right=int(prev.sum()),
                 old_pair_lost=int((prev&~still).sum()))
    return summary

