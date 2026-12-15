"""Frozen post-block L13 routing preflight. Fits use high-frequency shells only."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
# The host Torch optimizer imports a legacy ONNX generated with protobuf 3.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","python")
import torch
from torch import nn
from torch.nn import functional as F
from data_panel import ROOT, OPTIONS, load_panel, load_text
from data_generate import Codec, atomic_json, digest_file
try:
    import safetensors
except ImportError:
    sys.path.append('/data/250010109/dependency_packages/hf_transformers_qwen3')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'1201_spectral_training'))
from split_model import SplitModel, rms
SEEDS=(17,29,43)

def save_csv(p,rows):
    with p.with_suffix('.partial').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p.with_suffix('.partial').replace(p)

@torch.inference_mode()
def encoded(model,ids,lengths,batch,head=False,choices=None):
    """Read final nonpadding, non-first raw block output; right padding is future."""
    reps=[];pred=[]
    for start in range(0,len(ids),batch):
        le=lengths[start:start+batch]
        inp=torch.as_tensor(ids[start:start+batch,:int(le.max())],device=model.device,dtype=torch.long)
        ix=torch.arange(len(le),device=model.device)
        pos=torch.as_tensor(le-1,device=model.device,dtype=torch.long)
        assert bool((pos>0).all())
        x=model.embed(inp);rope=model.rope(inp)
        for i,l in enumerate(model.layers):
            x=l.finish(x,l.attn(rms(x,l.pre),rope))
            if i==13:
                reps.append(x[ix,pos].float().cpu().numpy())
                if not head:break
        if head:
            states=rms(x[ix,pos],model.norm).float()
            table=model.embed.weight.detach().float()
            logits=F.linear(states,table)
            co=torch.as_tensor(choices[start:start+batch],device=model.device)
            pred.extend(logits.gather(1,co.long()).argmax(1).cpu().tolist())
    return np.concatenate(reps),np.asarray(pred,dtype=np.int16)

def features(out,batch,device):
    fp=out/'frozen_l13_features.npz'
    manifest=json.loads((out/'data_manifest.json').read_text())
    model_sha=digest_file(Path(os.environ.get('QWEN_BASE','/data/250010109/model_cache/Qwen3-0.6B-Base-official'))/'model.safetensors')
    lineage=out/'probe_feature_lineage.json'
    if fp.exists() and lineage.exists():
        prev=json.loads(lineage.read_text())
        if prev.get('model_sha256')==model_sha and prev.get('hashes')==manifest['file_sha256']:
            valid_checksum='features_sha256' not in prev or digest_file(fp)==prev['features_sha256']
            if valid_checksum:
                with np.load(fp) as z:return {k:z[k] for k in z.files}
    model=SplitModel('A',17,device=device).eval().requires_grad_(False);codec=Codec()
    req=[];texts={};starts={}
    feat={}
    for split in ('train','val','test'):
        p=load_panel(split,root=out);docs=load_text(split,root=out)
        which=np.where(p['frequency']>=8)[0] if split=='train' else np.arange(len(docs))
        x,_=encoded(model,p['input_ids'][which],p['lengths'][which],batch)
        feat[split+'_x']=x
        for name in ('row_id','family_id','shell_id','labels'):
            feat[split+'_'+name]=p[name][which]
        indices=[]
        for i in which:
            q='Question: '+docs[i]['question']+'\nAnswer:'
            if q not in texts:
                texts[q]=len(req);req.append((q,int(p['family_id'][i])))
            indices.append(texts[q])
        starts[split]=np.asarray(indices)
        print('frozen L13',split,len(x),flush=True)
    qseq=[codec.ids(q) for q,f in req]
    lens=np.asarray(list(map(len,qseq)))
    ids=np.full((len(qseq),lens.max()),codec.pad,dtype=np.int32)
    for i,q in enumerate(qseq):ids[i,:len(q)]=q
    ans=np.array([codec.answer[f] for q,f in req])
    qrep,y=encoded(model,ids,lens,batch,head=True,choices=ans)
    for split,ix in starts.items():
        feat[split+'_qx']=qrep[ix]
        feat[split+'_question_answer']=y[ix]
        assert (y[ix]==feat[split+'_labels']).mean()==.25
    tmp=fp.with_suffix('.partial')
    with tmp.open('wb') as fo:np.savez_compressed(fo,**feat)
    tmp.replace(fp)
    atomic_json(out/'probe_feature_lineage.json',dict(model_sha256=model_sha,features_sha256=digest_file(fp),
          hashes=manifest['file_sha256'],method='raw output of decoder block 13 after attention and MLP residual writes, before next RMS norm',positions='length-1 answer colon; tokenize without special tokens; no position 0 pooled or fitted; native causal contextualization retains real first word',dtype='BF16 trunk; FP32 head and probes',question_baseline='all question-only strings scored with frozen dense full-vocabulary FP32 projection then restricted to each four candidates; identical literal questions share one score',
          unique_scored_question_strings=len(req),device=str(torch.cuda.get_device_name() if device.startswith('cuda') else device)))
    return feat

def linear(train,y,test,seed,device):
    mu=train.mean(0);scale=(train-mu).square().mean().sqrt().clamp_min(1e-6)
    tr=(train-mu)/scale
    gen=np.random.default_rng(seed);torch.manual_seed(seed)
    model=nn.Linear(tr.shape[-1],4).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    losses=[]
    for step in range(320):
        ids=torch.as_tensor(gen.integers(len(y),size=256),device=device)
        logit=model(tr[ids]);loss=F.cross_entropy(logit,y[ids])
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0 or step==319:losses.append(float(loss.detach().cpu()))
    with torch.inference_mode(): pred=[model((x-mu)/scale).argmax(1).cpu().numpy() for x in test]
    weights={'weight':model.weight.detach().cpu(),'bias':model.bias.detach().cpu(),'mean':mu.cpu(),'scale':scale.cpu(),'losses':losses}
    assert np.isfinite(losses).all()
    return pred,weights

@torch.inference_mode()
def spherical(train,test,seed,centered):
    mean=train.mean(0) if centered else torch.zeros_like(train[0]);x=F.normalize(train-mean)
    rng=np.random.default_rng(seed)
    centers=[x[rng.integers(len(x))]]
    while len(centers)<4:
        affin=x@torch.stack(centers).T;weights=(1.-affin.max(1).values).clamp_min(0).cpu().numpy().astype(float)
        centers.append(x[rng.choice(len(x),p=weights/weights.sum())])
    centers=torch.stack(centers);old=None
    for i in range(60):
        labels=(x@centers.T).argmax(1)
        if old is not None and torch.equal(labels,old):break
        updated=[]
        for c in range(4):
            mask=labels==c
            if not mask.any():updated.append(x[(x@centers.T).max(1).values.argmin()])
            else:updated.append(F.normalize(x[mask].mean(0),dim=0))
        centers=torch.stack(updated);old=labels
    result=[(F.normalize(t-mean)@centers.T).argmax(1).cpu().numpy() for t in test]
    return result,dict(centers=centers.cpu(),mean=mean.cpu(),iterations=i+1)

def summarize(out,pred,feat):
    stats=[];rng=np.random.default_rng(120303)
    def add(method,metric,subset,scores,n):
        scores=np.asarray(scores);a=rng.integers(0,3,(1000,3));b=rng.integers(0,4,(1000,4))
        boot=scores[a[:,:,None],b[:,None,:]].mean((1,2));lo,hi=np.quantile(boot,[.025,.975])
        stats.append(dict(method=method,metric=metric,subset=subset,n_items=n,mean=float(scores.mean()),lo=float(lo),hi=float(hi),
                          seed17=float(scores[0].mean()),seed29=float(scores[1].mean()),seed43=float(scores[2].mean())))
    for method,byseed in pred.items():
        if method.startswith('linear'):
            for split in ('train','val','test'):
                fam=feat[split+'_family_id'];sh=feat[split+'_shell_id']
                for label,mask in [('high',sh<2),('rare',sh==3)]:
                    if not mask.any():continue
                    scores=[[np.mean(byseed[s][split][mask&(fam==f)]==f) for f in range(4)] for s in SEEDS]
                    add(method,'family_accuracy',split+'_'+label,scores,int(mask.sum()))
        else:
            fam=feat['test_family_id'];sh=feat['test_shell_id'];mat=[];same=[];diff=[]
            for s in SEEDS:
                labs=byseed[s]['test']
                def dist(f,style):
                    v=labs[(fam==f)&(sh==style)];return np.bincount(v,minlength=4)/len(v)
                hi0=np.stack([(dist(f,0)+dist(f,1))/2 for f in range(4)])
                rare=np.stack([dist(f,3) for f in range(4)])
                cross=rare@hi0.T;sf=np.diag(cross);df=(cross.sum(1)-sf)/3
                same.append(sf);diff.append(df);mat.append(sf-df)
            add(method,'same_family_cocluster','test_rare_vs_high',same,int((sh!=2).sum()))
            add(method,'different_family_cocluster','test_rare_vs_high',diff,int((sh!=2).sum()))
            add(method,'selectivity_difference','test_rare_vs_high',mat,int((sh!=2).sum()))
    save_csv(out/'routing_probe_metrics.csv',stats)
    return stats

def append_report(out,stats):
    def get(m,k,ss):return next(r for r in stats if (r['method'],r['metric'],r['subset'])==(m,k,ss))
    def fmt(x,unit="%"):return f"{100*x['mean']:.2f}{unit} [{100*x['lo']:.2f}{unit}, {100*x['hi']:.2f}{unit}]"
    raw=get('spherical_raw','selectivity_difference','test_rare_vs_high');ctr=get('spherical_centered','selectivity_difference','test_rare_vs_high')
    acc=get('linear_full','family_accuracy','test_rare');high=get('linear_full','family_accuracy','test_high')
    question=get('linear_question','family_accuracy','test_rare')
    f=out/'data_audit.md';base=f.read_text().split('\n## 原始 L13 路由可学性')[0].rstrip()
    msg=['','## 原始 L13 路由可学性','',
        '读取冻结 Qwen3-0.6B-Base 的第 13 个零基解码块在 Attention、MLP 残差写回后的原始输出，位置为真实答案提示的最后一个冒号。令牌化不添加特殊符号，不将位置 0 送入拟合统计。原生前向仍可使用第一个实际词。所有分割保持模板频次与题档隔离。','',
        f"单层四分类器使用训练 16 档、8 档的 13,716 份档案，每份取一个 1,024 维状态。独立测试高频问法族号准确率 {fmt(high)}，训练未见的稀有问法（1,024 题）为 **{fmt(acc)}**。只给问题、同法另训的族号预测为 {fmt(question)}。问题单独预测最终答案在所有分割均为恰好 25.00%，已通过冻结完整词表 FP32 投影复核。还原族号说明意图可读性，不能单独证明模型学会两跳检索。",'',
        f"只对高频训练向量拟合球面四簇，在测试中比较稀有壳与两种高频壳。同族同簇率减异族同簇率为 **{fmt(raw,' pp')}**。用高频训练均值中心化后另做对照得到 {fmt(ctr,' pp')}。异族参照等权跨其余三族，匹配外壳与频次，不用家族标签选择簇中心。",'',
        '区间来自 1,000 次对模型种子与四个规则族的配对重采样，各族内使用完整留出题。只有每族一套稀有问法，推及全新语言表达仍需独立多模板面板。多项线性与聚类结果均随逐题记录归档。','',
        '[探针与聚类统计](routing_probe_metrics.csv) · [逐题预测](routing_probe_predictions.csv) · [输入状态来源](probe_feature_lineage.json)']
    f.write_text(base+'\n'+'\n'.join(msg)+'\n')

def main(out,batch,device):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    feat=features(out,batch,device);ss=('train','val','test')
    y=torch.as_tensor(feat['train_family_id'],device=device,dtype=torch.long)
    assert (feat['train_shell_id']<2).all() and len(set(feat['test_row_id']))==4096
    pred={};weights={};records=[]
    for source,key in [('full','_x'),('question','_qx')]:
        xs=[torch.as_tensor(feat[k+key],device=device) for k in ss]
        methods=['linear_'+source]+(['spherical_raw','spherical_centered'] if source=='full' else [])
        for method in methods:
            pred[method]={};weights[method]={}
            for seed in SEEDS:
                result,ckpt=(linear(xs[0],y,xs,seed,device) if method.startswith('linear') else spherical(xs[0],xs,seed,method.endswith('centered')))
                pred[method][seed]=dict(zip(ss,result));weights[method][seed]=ckpt
                print(method,seed,'complete',flush=True)
    stats=summarize(out,pred,feat)
    for split in ('val','test'):
        for i,row in enumerate(feat[split+'_row_id']):
            for seed in SEEDS:
                records.append(dict(split=split,row_id=int(row),family=int(feat[split+'_family_id'][i]),shell=int(feat[split+'_shell_id'][i]),seed=seed,
                            question_only_answer=int(feat[split+'_question_answer'][i]),gold_answer=int(feat[split+'_labels'][i]),**{m:int(s[seed][split][i]) for m,s in pred.items()}))
    save_csv(out/'routing_probe_predictions.csv',records)
    torch.save(weights,out/'routing_probes.pt');append_report(out,stats)
    from data_probe_details import detailed
    detailed(out)
    atomic_json(out/'routing_probe_done.json',dict(status='complete',seconds=time.time()-start,seeds=SEEDS,high_training=len(y),rare_test=1024,metrics=stats))
    print('routing preflight complete',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT);ap.add_argument('--batch',type=int,default=48);ap.add_argument('--device',default='cuda')
    args=ap.parse_args();main(args.out,args.batch,args.device)
