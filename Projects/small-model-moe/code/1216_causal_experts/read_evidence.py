"""Package the already-scored A16 examples, A17 repairs, A19/A22 interventions, A23 policies."""
from pathlib import Path
import sys,csv,json,math
import numpy as np
import torch

from util import ROOT,save,sha,HERE
from real_results import verify
from value_ridge import dictionaries, batch, encode, choose, submodels


@torch.no_grad()
def label_examples(i,panels):
    a=ROOT/f'a23_action_{i}'
    b=ROOT/f'a23_{i}'
    ref=ROOT/f'a17_fit_{i}'
    verify(a);verify(b);verify(ref)
    dics=dictionaries(ref)
    m=torch.load(a/'model.pt',map_location='cpu',weights_only=True)
    fits={name:(w.cuda(),v.cuda()) for name,(w,v) in m['models'].items()}
    with np.load(a/'scores.npz') as z:
        ids=z['labels'].tolist()
        actions=z['index']
    which='s2803' if not i else 's2785'
    for case in panels:
        if not case['model'].startswith(which):continue
        case['model']='f10.3' if not i else 'f5b.4'
        for h in case['items']:
            doc=h['doc'];t=h['position'];s=doc//32*32
            rows=batch(b,s)
            row=(doc-s)*256+t
            assert rows['fresh'][doc-s,t] and rows['tail'][doc-s,t]
            enc=encode(rows,dics)
            p=enc['q'][row]
            assert abs(p.sum().item()-1)<2.e-6 and np.max(abs(p.cpu().numpy()-h['q']))<2.e-6
            h['q']=p.tolist()
            gain=rows['value'][doc-s,t]
            loss=rows['nll'][doc-s,t]
            assert abs(loss.item()-h['nll'][0])<5.e-5,(loss,h['nll'][0])
            h['nll']=loss.item()
            for k in ['aligned','parent','uniform','deployed','r','last','public']:h.pop(k)
            h['gain']=gain.tolist()
            pred=choose(enc,fits,m['default'].cuda())
            h['policy']={}
            for tag in ['h','q','mse_181','mse_182','random_181','score_181']:
                action=int(actions[doc-2048,t,ids.index(tag)])
                assert pred[tag][row].item()==action
                w,bias=fits[tag]
                linear=enc[tag][row]@w+bias
                assert int(torch.cat([linear.new_zeros(1),linear]).argmax())==action
                info=dict(selected=action,forecast=linear.tolist())
                if tag.startswith('mse_'):
                    # Uncentered additive decomposition, offset absorbs feature centering.
                    z=enc[tag][row]
                    term=w*z.unsqueeze(-1)
                    torch.testing.assert_close(bias+term.sum(0),linear,atol=1.e-6,rtol=1.e-5)
                    info['offset']=bias.tolist()
                    info['features']=[dict(i=int(j),activation=float(z[j]),contributions=term[j].tolist())
                          for j in torch.nonzero(z>0).flatten().tolist()]
                h['policy'][tag]=info
            assert actions[doc-2048,t,ids.index('oracle')]==int(torch.cat([gain.new_zeros(1),gain]).argmax())


def short(x):
    try:return float(x)
    except ValueError:return x


def selected(tag,table,condition):
    d=ROOT/tag
    verify(d)
    records=[]
    for r in csv.DictReader(open(d/table)):
        if condition(r):records.append({k:short(v) for k,v in r.items()})
    assert len(records)>0
    return records


def build(out):
    cases=out/'english_cases.json'
    panels=json.load(open(cases))
    torch.backends.cuda.matmul.allow_tf32=False
    for i in [0,1]:label_examples(i,panels)
    assert len(panels)==6 and sum(len(e['items']) for e in panels)==12
    data=dict(panels=panels)
    data['repairs']=selected('a17_summary','summary.csv',lambda r:r['method'].split('_')[0]
        in ('raw','pca','ortho','svd','mse','score') and not any(s in r['method'] for s in ('181','182')))
    data['slope']=selected('a21_summary','summary.csv',lambda r:r['side']=='full' and r['against']=='zero')
    data['read']=selected('a19_summary','summary.csv',lambda r:r['side']=='full' and r['control']=='base')
    data['write']=selected('a22_summary','summary.csv',lambda r:r['side']=='full' and r['control']=='base')
    data['decision']=selected('a23_summary','comparisons.csv',lambda r:r['control']=='abstain')
    data['gate']=selected('a24','summary.csv',lambda r:r['control']=='keep')
    data['sources']={k:sha(ROOT/k/'manifest.json') for k in
        ['a17_summary','a19_summary','a21_summary','a22_summary','a23_summary','a24',
          'a23_0','a23_1','a23_action_0','a23_action_1']}
    data['sources'].update(english_cases=sha(cases),extract=sha(HERE/'read_evidence.py'))
    save(out/'read_evidence.json',data)
    for p in panels:
        for e in p['items']:
            s=e['policy']['mse_181']['selected']
            print(e['answer'],s,round(([0]+e['gain'])[s],6),int(np.argmax([0]+e['gain'])),flush=True)


if __name__=='__main__':build(Path(sys.argv[1]))

