from tables import *
from replay import load_model,torch
@torch.inference_mode()
def main():
    net=load_model()
    rows=make(121601,2)
    answers=[]
    for form in range(4):
        for h in (0,1,2):
            a=prompts(rows,form,h)
            X=torch.tensor(a['x'],device='cuda')
            pred=torch.cat([net(input_ids=v,use_cache=False,exit_at_step=3,logits_to_keep=1).logits[:,0].float().cpu() for v in X.split(16)])
            assert torch.isfinite(pred).all()
            pred=pred.numpy()
            pred4=np.take_along_axis(pred,a['code'],axis=1).argmax(1)
            ok=pred.argmax(1)==a['code'][np.arange(len(pred)),a['label']]
            r=dict(form=form,h=h,length=X.size(1),full=float(ok.mean()),choice=float((pred4==a['label']).mean()),
                   both=[float((ok&ok[np.arange(len(ok))^bit]).mean()) for bit in (2,1,3)])
            print(r,flush=True);answers.append(r)
    (ROOT/'dev.json').write_text(json.dumps(answers,indent=2))
if __name__=='__main__':main()
