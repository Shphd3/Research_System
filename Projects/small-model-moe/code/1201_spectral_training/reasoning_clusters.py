"""Train-only fitted readout dictionary and cluster selection before the answer token."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from reasoning_probes import OUT, ROOT, TOKENIZER, Tokenizer, start_model, batch, save_table
from data_panel import RULE, LEFT, RIGHT

class Dictionary(nn.Module):
    def __init__(self, width, coords=2048, k=16):
        super().__init__()
        self.k=k;self.encode=nn.Linear(width,coords);self.decode=nn.Linear(coords,width,bias=False)
        with torch.no_grad():self.decode.weight.copy_(self.encode.weight.T)
        self.register_buffer('mean',torch.zeros(width));self.register_buffer('scale',torch.ones(()))
    def code(self,x):
        v,ix=self.encode((x-self.mean)/self.scale).relu().topk(self.k,dim=-1)
        return x.new_zeros((len(x),self.encode.out_features)).scatter_(1,ix,v)
    def forward(self,x):
        code=self.code(x)
        return self.decode(code)*self.scale+self.mean,code

def dictionary_fit(x,device):
    torch.manual_seed(120104)
    d=Dictionary(x.shape[1]).to(device);data=torch.tensor(x,device=device)
    d.mean.copy_(data.mean(0));d.scale.copy_((data-d.mean).square().mean().sqrt().clamp_min(1e-6))
    opt=torch.optim.Adam(d.parameters(),lr=1e-3)
    g=torch.Generator('cpu').manual_seed(120104)
    for epoch in range(15):
        for ix in torch.randperm(len(data),generator=g).split(128):
            src=data[ix];pred,_=d(src)
            loss=F.mse_loss(pred,src)/d.scale.square()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return d

@torch.inference_mode()
def sparse_features(d,arr,device):
    pred=[];codes=[]
    for a in np.array_split(arr,max(1,int(np.ceil(len(arr)/256)))):
        x=torch.tensor(a,device=device);r,z=d(x)
        pred.append(r.cpu().numpy());codes.append(z.cpu().numpy())
    rec=np.concatenate(pred);z=np.concatenate(codes)
    energy=np.sum((arr-arr.mean(0))**2)
    return z,dict(rows=len(arr),reconstruction_MSE=float(np.mean((arr-rec)**2)),residual_over_centered_variance=float(np.sum((arr-rec)**2)/max(energy,1e-12)),residual_over_raw_energy=float(np.sum((arr-rec)**2)/max(np.sum(arr**2),1e-12)),mean_nonzero=float((z>0).sum(1).mean()),active_dictionary_features=int((z>0).any(0).sum()))

def paraphrase(row):
    lines=row['prompt'].splitlines();s,left,right,_=lines[-1].split()
    return 'State tables:\n'+'\n'.join(reversed(lines[:4]))+f'\nLookup order: {left} then {right}. Start: {s}. Result:'

def same_and_different(combo):
    rel=[x for x in range(16) if RULE[x]==RULE[combo]]
    return rel[(rel.index(combo)+1)%len(rel)],(combo//4)*4+(combo%4+1)%4

def select_examples():
    train=[json.loads(l) for l in (ROOT/'train.jsonl').open()][:4096]
    test=[json.loads(l) for l in (ROOT/'test.jsonl').open()]
    index={}
    for c in range(16):
        for answer in 'LMNP':
            pool=[i for i,r in enumerate(test) if r['gold']['combo']==c and r['answer']==answer]
            index[c,answer]=pool
    # Triplets are disjoint and share the exact answer. The two comparators have equal template length.
    selected=[];triplets=[]
    for c in range(16):
        friend,rival=same_and_different(c)
        for answer in 'LMNP':
            for j in range(16):
                group=[test[index[c,answer][j]],test[index[friend,answer][16+j]],test[index[rival,answer][32+j]]]
                triplets.append([len(selected)+k for k in range(3)]);selected.extend(group)
    assert len({row['id'] for row in selected})==len(selected)
    return train,selected,np.array(triplets)

@torch.inference_mode()
def features(model,tok,rows,reword,vocab):
    cols={k:[] for k in ('input','tail','front','whole','lexical')}
    for i in range(0,len(rows),64):
        group=rows[i:i+64]
        seqs=[tok.encode(paraphrase(r) if reword else r['prompt'],add_special_tokens=False).ids for r in group]
        lens={len(s) for s in seqs};assert len(lens)==1
        ids,n=batch(seqs,model.device)
        res=model.features(ids,n)
        t=res['tail_write'].float().cpu().numpy(); h=res['head_write']
        x=res['x'][torch.arange(len(n),device=model.device),n-1].float().cpu().numpy()
        cols['input'].append(x);cols['tail'].append(t)
        if h is not None:
            head=h.float().cpu().numpy();cols['front'].append(head);cols['whole'].append(head+t)
        else: cols['whole'].append(t)
        bow=np.zeros((len(group),len(vocab)+1),np.float32)
        for j,seq in enumerate(seqs):
            for s in seq:bow[j,vocab.get(s,len(vocab))]+=1
        cols['lexical'].append(bow)
    return {k:np.concatenate(v) for k,v in cols.items() if v}

def summarize(z0,z1,tr,rng):
    a,p,n=tr.T
    yes=(z0[a]==z1[p]);no=(z0[a]==z1[n]);delta=yes.astype(float)-no
    # Base instances are used only once across all three roles.
    gen=np.random.default_rng(120108)
    means=np.asarray([delta[gen.integers(len(delta),size=len(delta))].mean() for _ in range(1000)])
    return dict(triplets=len(tr),same_rule=float(yes.mean()),different_rule_close_words=float(no.mean()),gap=float(delta.mean()),lo=float(np.quantile(means,.025)),hi=float(np.quantile(means,.975)))

def permuted_rule_pairs(rows,trials=50):
    # Shuffle labels independently of outputs, keep answers and preassigned roles. As a null this breaks lexical matching.
    base=np.arange(len(rows));y=np.asarray([r['answer'] for r in rows]);rng=np.random.default_rng(120113)
    for trial in range(trials):
        lab=rng.permutation([RULE[r['gold']['combo']] for r in rows])
        tri=[]
        for p in base[::3]:
            pool=(y==y[p])&(base%3==1)
            same=np.flatnonzero(pool&(lab==lab[p]));diff=np.flatnonzero(pool&(lab!=lab[p]))
            tri.append([p,rng.choice(same),rng.choice(diff)])
        yield np.asarray(tri)

def sparse_figure(folder,d,probe_folder,device,ref):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=np.load(probe_folder/'step_features.npz');keys=data['keys'];raw=data['tail']
    z,met=sparse_features(d,raw,device)
    panels=[];probes=['destination','weather','decision','guided_weather','guided_decision']
    for tag in ['original','weather','irrelevant']:
        ix=[np.flatnonzero(np.all(keys==['weather-00',tag,s],axis=1))[0] for s in probes]
        panels.append(z[ix])
    if ref is None:
        # Figure-only selection on other stories; all panels and future checkpoints use these same dictionary coordinates.
        other=(keys[:,0]!='weather-00')&np.char.startswith(keys[:,0],'weather-')
        coord=np.argsort(-z[other].mean(0))[:16]
    else: coord=np.asarray(ref)
    np.save(folder/'figure_coordinate_ids.npy',coord)
    fig,axes=plt.subplots(1,3,figsize=(11.8,3.3),sharey=True,layout='constrained')
    lim=max(p[:,coord].max() for p in panels)
    for ax,title,mat in zip(axes,['Original','Weather swap','Bag-color edit'],panels):
        im=ax.imshow(mat[:,coord],cmap='magma',vmin=0,vmax=max(lim,1e-7),aspect='auto');ax.set_title(title);ax.set_xlabel('TopK dictionary feature ID')
        ax.set_xticks(range(len(coord)),coord,rotation=65,fontsize=6)
    axes[0].set_yticks(range(5),['Destination','Local weather','Raw action','Weather | destination','Action | prior steps'])
    fig.colorbar(im,ax=list(axes),label='Coefficient',shrink=.85);fig.savefig(folder/'weather_sae.png',dpi=300);fig.savefig(folder/'weather_sae.pdf');plt.close(fig)
    return met

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',default='C');p.add_argument('--checkpoint',type=Path);p.add_argument('--tag',required=True);p.add_argument('--dictionary-from',type=Path);args=p.parse_args()
    torch.set_num_threads(4);g=np.random.default_rng(120104)
    path=OUT/args.tag/'clusters';path.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(TOKENIZER));model=start_model(args.arm,args.checkpoint)
    train,test,tr=select_examples()
    vocab={v:i for i,v in enumerate(sorted({s for r in train for s in tok.encode(r['prompt'],add_special_tokens=False).ids}))}
    training=features(model,tok,train,False,vocab);print('discovery',len(train),flush=True)
    standard=features(model,tok,test,False,vocab);changed=features(model,tok,test,True,vocab)
    if args.dictionary_from:
        d=Dictionary(1024).to(model.device);d.load_state_dict(torch.load(args.dictionary_from,map_location=model.device));ref=np.load(args.dictionary_from.parent/'figure_coordinate_ids.npy')
    else:d=dictionary_fit(training['tail'],model.device);ref=None
    torch.save(d.state_dict(),path/'sae.pt');quality=[]
    for split,bank in [('train',training),('test',standard),('test_new_template',changed)]:
        codes,stat=sparse_features(d,bank['tail'],model.device);bank['sparse']=codes;quality.append(dict(panel=split,**stat))
    probes=OUT/args.tag
    if (probes/'step_features.npz').exists():
        stat=sparse_figure(path,d,probes,model.device,ref);quality.append(dict(panel='english_probes',**stat))
    save_table(path/'reconstruction.csv',quality)
    rows=[];loads=[];examples=[];control=list(permuted_rule_pairs(test))
    for view,xx in training.items():
        with threadpool_limits(limits=2):
            km=KMeans(n_clusters=4,random_state=713,n_init=5,max_iter=100).fit(xx)
            z=km.predict(standard[view]);z2=km.predict(changed[view])
        np.save(path/(view+'_centers.npy'),km.cluster_centers_)
        for template,c in [('base',z),('changed',z2)]:
            rr=summarize(z,c,tr,g);a=tr[:,0]
            null=[]
            for alt in control:
                i,j,k=alt.T;null.append(np.mean(z[i]==c[j])-np.mean(z[i]==c[k]))
            rows.append(dict(view=view,paired_templates='base_to_'+template,shuffled_rule_gap=np.mean(null),**rr))
            for cluster in range(4):
                members=np.flatnonzero(c==cluster);loads.append(dict(view=view,template=template,cluster=cluster,count=len(members),share=len(members)/len(c)))
                if view in ['tail','sparse']:
                    for idx in members[:3]:
                        r=test[idx];examples.append(dict(view=view,template=template,cluster=cluster,id=r['id'],combo=r['gold']['combo'],family=r['gold']['family'],answer=r['answer'],prompt=paraphrase(r) if template=='changed' else r['prompt']))
        np.savez(path/(view+'_assignments.npz'),base=z,changed=z2,base_ids=np.asarray([r['id'] for r in test]),triplets=tr)
    save_table(path/'selectivity.csv',rows);save_table(path/'loads.csv',loads)
    (path/'examples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in examples));print('complete',quality,flush=True)
if __name__=='__main__':main()
