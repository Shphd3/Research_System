"""Replay frozen Q/K scores and retain paired long-tail margins and common terms."""

import csv
import fcntl
import json
from time import perf_counter

import numpy as np
import torch

from score_effect_official import GPU_LOCK, OLD, OUT, LENGTH, Operator, collect, sources

OUTPUT = OUT / 'attention' / 'common_pair_margin_fit'


@torch.inference_mode()
def run(batch_size=32):
    root = OUT / 'qwen35'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with np.load(OUT / 'routing/groups8/qwen35_labels.npz') as data:
        shared, expected_docs = data['shared'], data['holdout_docs']
    with np.load(OUT / 'qwen35_fresh.npz') as data:
        docs, ids, values = data['docs'], data['j'], data['v']
    with np.load(OLD / 'input_fresh.npz') as data:
        tokens = data['qwen35']
        assert np.array_equal(docs,data['docs']) and np.array_equal(docs,expected_docs)
    with np.load(OLD / 'input_build.npz') as data:
        vocab = np.bincount(data['qwen35'][:,:LENGTH].ravel(),minlength=tokens.max()+1)
    gold = sources(tokens,vocab)['repeat_rare20']
    assert gold.any(-1).sum()==6086
    document_index=np.flatnonzero(gold.any(axis=(1,2)))
    op=Operator(torch.load(root/'attention_operator.pt',map_location='cuda',weights_only=True))
    assert json.loads((root/'native_parity.json').read_text())['weight_mean_tv'] < .01
    projected=op.projection(torch.from_numpy(np.load(OUT/'qwen35_decoder.npy')).cuda().float()*op.input_gamma)
    shared=torch.as_tensor(shared,device='cuda')
    hidden=np.load(root/'h_fresh.npy',mmap_mode='r')
    scales=np.load(root/'rms_fresh.npy',mmap_mode='r')
    outputs=[]
    maximum_error=0.
    started=perf_counter()
    for start in range(0,len(document_index),batch_size):
        batch=document_index[start:start+batch_size]
        h=torch.from_numpy(hidden[batch]).cuda().float()
        rms=torch.from_numpy(scales[batch]).cuda().float()
        code=torch.as_tensor(ids[batch].astype(np.int64),device='cuda').reshape(-1,50)
        coeff=torch.as_tensor(values[batch],device='cuda').float().reshape_as(code)
        where,slot=torch.where(shared[code]&(coeff!=0))
        common=collect(projected,where,code[where,slot],coeff[where,slot],None,len(code))
        common=common.reshape(*h.shape[:2],-1)*rms[...,None]
        native=op.projection((h*rms[...,None]*op.input_gamma).bfloat16().float())
        normalization=op.normalization(native)
        q,k=op.qk(native,normalization)
        qc,kc=op.qk(common,normalization)
        components=torch.stack((op.dot(q-qc,k-kc),op.dot(qc,kc),op.dot(qc,k-kc),op.dot(q-qc,kc)))
        difference=(components.sum(0)-op.dot(q,k)).abs().max().item()
        maximum_error=max(maximum_error,difference)
        host=components.cpu().numpy()
        for local,d in enumerate(batch):
            for t in np.flatnonzero(gold[d].any(-1)):
                plus=int(np.flatnonzero(gold[d,t])[-1])
                candidates=np.flatnonzero((np.arange(LENGTH)<t)&~gold[d,t]&
                                          (tokens[d,1:]!=tokens[d,t+1]))
                if not len(candidates):
                    continue
                near=candidates[np.argmin(np.abs(candidates-plus))]
                same=candidates[tokens[d,candidates]==tokens[d,plus]]
                for head in range(op.heads):
                    baseline=host[0,local,head,t]
                    alternatives=[('strong',candidates[np.argmax(baseline[candidates])]),('near',near)]
                    if len(same):
                        alternatives.append(('same_token',same[np.argmax(baseline[same])]))
                    row=host[:,local,head,t].astype(np.float64)
                    for policy,minus in alternatives:
                        m0,dcc,dq,dk=row[:,plus]-row[:,minus]
                        outputs.append(dict(doc=int(docs[d]),query=int(t),head=head,
                                            positive=plus,negative=int(minus),policy=policy,
                                            target_frequency=int(vocab[tokens[d,t+1]]),m0=m0,dcc=dcc,
                                            dq_common=dq,dk_common=dk,delta=dcc+dq+dk,margin=m0+dcc+dq+dk))
        if start%(32*32)==0:
            print('documents',start+len(batch),'/',len(document_index),'pairs',len(outputs),flush=True)
    assert maximum_error < 1e-3 and outputs
    path=OUTPUT/'pairs.csv'
    temporary=path.with_suffix('.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)
    temporary.replace(path)
    receipt=dict(queries=int(gold.any(-1).sum()),docs_with_query=len(document_index),rows=len(outputs),
                 maximum_replay_error=maximum_error,seconds=perf_counter()-started)
    (OUTPUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with GPU_LOCK.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run()
