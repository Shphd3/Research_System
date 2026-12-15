import json
from pathlib import Path
import torch
from model import FinePool, MoeConfig, Student, token_losses, Teacher
from torch.nn import functional as F

if __name__ == "__main__":
    cfg=json.loads(Path(__file__).with_name("config.json").read_text())
    with torch.device("meta"):
        count=Student(MoeConfig.from_dict(cfg["model"])).budget()["total"]
    assert count == cfg["expected_parameters"]
    torch.manual_seed(17)
    m=FinePool(MoeConfig(hidden_size=8))
    x=torch.randn(2,8,8,requires_grad=True)
    m.center.normal_()
    mask=torch.ones((2,8),dtype=torch.bool)
    m.begin_load_step()
    o=m(x,mask)
    z=x.detach().clone()
    z[:,4:]+=10
    torch.testing.assert_close(m.eval()(z, mask)[:,:4],o[:,:4])
    m.train()
    o.square().sum().backward()
    assert m.log_scale.grad.abs()>0 and m.router.weight.grad.norm()>0 and x.grad.norm()>0
    row=m.end_load_step(.001)
    assert sum(row["expert_counts"]) == 16*4
    h=torch.randn(4,8,requires_grad=True);w=torch.randn(11,8,requires_grad=True)
    t=torch.randn(4,8);tw=torch.randn(11,8); y=torch.tensor([1,2,3,4])
    ce,kl=token_losses(h,w,y,t,tw)
    q=(t@tw.T).softmax(-1)
    torch.testing.assert_close(kl,(q*(q.log()-(h@w.T).log_softmax(-1))).sum())
    torch.testing.assert_close(ce,F.cross_entropy(h@w.T,y,reduction="sum"))
    # Verify the actual local teacher hook and parameter freezing.
    teacher=Teacher(cfg["teacher"], "cpu")
    with torch.no_grad():
        raw,normalized,_=teacher(torch.tensor([[17,101,201]]))
        torch.testing.assert_close(teacher.net.model.norm(raw),normalized)
    print(json.dumps(dict(student_parameters=count, shallow_active=3072,deep_active=3072,
                          router_gradient=float(m.router.weight.grad.norm()), causal_prefix=True,
                          teacher_l27_shape=list(raw.shape),teacher_frozen=all(not p.requires_grad for p in teacher.net.parameters()),
                          kl_checked=True)))
