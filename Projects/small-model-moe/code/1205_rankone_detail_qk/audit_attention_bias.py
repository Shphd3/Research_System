"""Frozen repairs to test which part of the trained two-map computation matters."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit_detail_ablation import Replay
from audit_k_common import corpus_loss, load_checkpoint
from audit_sae_features import CONTEXT, EXPERTS, LAYERS, evaluation_counts, rows_csv
from paired_readout import load_eval
from rankone import span_basis

SEEDS = (17, 29, 43)
ARMS = ("shuffle17","shuffle29","shuffle43","shuffle17_norm","joint","joint_entropy")
SCOPES = ("overall","SAE_D01")


@dataclass
class Readout:
    site: object
    x: torch.Tensor
    qr: torch.Tensor
    delta: torch.Tensor
    gate: torch.Tensor
    route: torch.Tensor
    qf: torch.Tensor
    kf: torch.Tensor
    qd: torch.Tensor
    kd: torch.Tensor
    v: torch.Tensor
    shared: torch.Tensor
    rotary: tuple
    basis: torch.Tensor
    gamma: float

    @staticmethod
    def make(site, x, rotary):
        qc, qr = site.q_proj.forward_split(x)
        kc, kr = site.k_proj.forward_split(x)
        v = site.heads(site.v_proj(x),site.nk)
        qf = site.position(qc+qr,site.q_norm,site.nq,*rotary)
        kf = site.position(kc+kr,site.k_norm,site.nk,*rotary)
        shared = site.attention(qf,kf,v)
        delta,gate,route,_=site.q_side(x,qr)
        basis = span_basis(site.q_proj.u.detach()).to(delta.dtype)
        delta = delta - (delta @ basis) @ basis.T
        qd = site.position(qr+delta,site.q_norm,site.nq,*rotary)*gate[:,None,:,None].to(qr.dtype)
        kd = site.position(kr,site.k_norm,site.nk,*rotary)
        gamma = float(site.mix_logit.sigmoid().to(shared.dtype))
        return Readout(site,x,qr,delta,gate,route,qf,kf,qd,kd,v,shared,rotary,basis,gamma)

    def read(self, q):
        detail = self.site.attention(q,self.kd,self.v)
        merged = torch.lerp(self.shared,detail,self.gamma)
        return self.site.o_proj(merged.transpose(1,2).flatten(2))

    def joined_values(self, scale):
        # Concatenation makes the dot product equal the weighted sum of native logits.
        q = torch.cat(((self.qf.float()*(1-self.gamma)).to(self.qf),
                       (self.qd.float()*self.gamma).to(self.qd)),dim=-1)
        k = torch.cat((self.kf,self.kd),dim=-1)
        v = torch.cat((self.v,torch.zeros_like(self.v)),dim=-1)
        r = self.site.nq//self.site.nk
        h = F.scaled_dot_product_attention(q,k.repeat_interleave(r,1),v.repeat_interleave(r,1),
            is_causal=True,dropout_p=0.,scale=scale/self.site.d**.5)
        return h[...,:self.site.d].contiguous()

    def joined(self, scale):
        return self.site.o_proj(self.joined_values(scale).transpose(1,2).flatten(2))

    def with_routes(self, alternative, norm_matched):
        x = self.x.flatten(0,1)
        selected = alternative.flatten()
        delta = self.delta.new_zeros((x.size(0),self.delta.size(-1)))
        for j,expert in enumerate(self.site.q_side.experts):
            rows = (selected==j).nonzero().flatten()
            add = expert(x.index_select(0,rows))
            delta.index_add_(0,rows,add.to(delta.dtype))
        delta = delta.view_as(self.delta)
        delta = delta - (delta @ self.basis) @ self.basis.T
        max_error = 0.
        if norm_matched:
            target = self.delta.float().norm(dim=-1)
            scale = target/delta.float().norm(dim=-1).clamp_min(1e-12)
            delta = (delta.float()*scale[...,None]).to(delta)
            max_error = float(((delta.float().norm(dim=-1)-target).abs()/target.clamp_min(1e-8)).max())
        q = self.site.position(self.qr+delta,self.site.q_norm,self.site.nq,*self.rotary)
        q = q*self.gate[:,None,:,None].to(self.qr.dtype)
        return self.read(q),max_error

    def score_sample(self, count):
        indices=torch.linspace(0,self.qr.shape[1]-1,count,device=self.qr.device,dtype=torch.long)
        r=self.site.nq//self.site.nk
        with torch.autocast("cuda",enabled=False):
            full=(self.qf[:,:,indices].float() @ self.kf.float().repeat_interleave(r,1).transpose(-1,-2))/self.site.d**.5
            detail=(self.qd[:,:,indices].float() @ self.kd.float().repeat_interleave(r,1).transpose(-1,-2))/self.site.d**.5
            mask=torch.arange(self.qr.shape[1],device=self.qr.device)>indices[:,None]
            p=torch.lerp(full.masked_fill(mask,-torch.inf).softmax(-1),
                         detail.masked_fill(mask,-torch.inf).softmax(-1),self.gamma)
            energy=torch.lerp(full,detail,self.gamma).masked_fill(mask,-torch.inf)
        return entropy(p),energy,indices


def entropy(probs):
    return -(probs*probs.clamp_min(1e-30).log()).sum(-1)


def permute(native, counts, seed):
    actual = native.cpu().numpy()
    assigned = actual.copy()
    random = np.random.default_rng(seed)
    quarter = np.arange(actual.shape[1])//(CONTEXT//4)
    for row in range(len(actual)):
        for region in np.unique(quarter):
            for tail in np.unique(counts[row]):
                chosen = np.flatnonzero((quarter==region)&(counts[row]==tail))
                assigned[row,chosen] = random.permutation(actual[row,chosen])
                assert np.array_equal(np.bincount(actual[row,chosen],minlength=EXPERTS),
                                      np.bincount(assigned[row,chosen],minlength=EXPERTS))
    return torch.as_tensor(assigned,device=native.device)


def apply_layer(model,replay,layer,attention):
    block = model.layers[layer]
    x = replay.prefix[layer]+attention
    x = x+block.moe(block.norm2(x),replay.valid)
    for downstream in model.layers[layer+1:]:
        x=replay.block(downstream,x)
    return model.norm(x)


def score(model,hidden,y,tail):
    loss = corpus_loss(model,hidden,y).double().cpu().numpy()
    return np.stack((loss.sum(1),(loss*tail).sum(1)),axis=1)


def calibrate(model,raw,sequences):
    target = {i:[] for i in LAYERS}
    logits = {i:[] for i in LAYERS}
    error = {}
    for seq in sequences.reshape(-1,2):
        index = seq[:,None]*CONTEXT+np.arange(CONTEXT)
        inp = torch.as_tensor(raw[index],device="cuda")
        replay = Replay(model,inp)
        for layer in LAYERS:
            block=model.layers[layer]
            normed=block.norm1(replay.prefix[layer])
            cached=Readout.make(block.self_attn,normed,replay.rotary)
            native=block.self_attn(normed,*replay.rotary)[0]
            torch.testing.assert_close(cached.read(cached.qd),native,rtol=0,atol=0)
            ent,combined,pos=cached.score_sample(16)
            target[layer].append(ent.flatten())
            logits[layer].append(combined.reshape(-1,CONTEXT))
            with torch.autocast("cuda",enabled=False):
                reference=combined.softmax(-1) @ cached.v.float().repeat_interleave(cached.site.nq//cached.site.nk,1)
                delta=(cached.joined_values(1.)[:,:,pos].float()-reference)
                rel=float(delta.square().sum().sqrt()/reference.square().sum().sqrt().clamp_min(1e-8))
                error[layer] = max(error.get(layer,0.),rel)
    assert max(error.values())<.01,error
    result={}
    for layer in LAYERS:
        wanted=float(torch.cat(target[layer]).mean())
        values=torch.cat(logits[layer])
        lo,hi=.01,12.
        for _ in range(16):
            current=(lo+hi)/2
            measured=float(entropy((values*current).softmax(-1)).mean())
            if measured>wanted:
                lo=current
            else:
                hi=current
        scale=(lo+hi)/2
        achieved=float(entropy((values*scale).softmax(-1)).mean())
        assert abs(achieved-wanted)<.01,(layer,achieved,wanted)
        result[layer]=dict(scale=scale,native_entropy=wanted,matched_entropy=achieved,
                           joint_entropy=float(entropy(values.softmax(-1)).mean()),
                           joint_kernel_relative_error=error[layer])
    return result


def summarize(sums,counts):
    rng=np.random.default_rng(73)
    n=sums.shape[-2]
    boot=rng.multinomial(n,np.full(n,1/n),size=2000)
    rows=[]
    for i,layer in enumerate(LAYERS):
        series=sums[i]
        names=("native",*ARMS,"shuffle_mean")
        series=np.concatenate((series,series[1:4].mean(0)[None]))
        for j,name in enumerate(names):
            diff=series[j]-series[0]
            for k,scope in enumerate(SCOPES):
                effects=diff[:,k]
                weights=counts[:,k]
                limits=np.quantile((boot@effects)/(boot@weights),[.025,.975])
                rows.append(dict(layer=layer,arm=name,scope=scope,delta=float(effects.sum()/weights.sum()),
                    nll=float(series[j,:,k].sum()/weights.sum()),ci_low=float(limits[0]),ci_high=float(limits[1])))
    return rows


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    model,cfg,_,sha=load_checkpoint(args.config,args.checkpoint,args.out)
    raw,sparse,bins=load_eval(cfg)
    chosen=np.load(args.routes)["sequence_pairs"].flatten()
    assert len(np.unique(chosen))==256
    # Keep every calibration sequence outside the previous gradient panel.
    left=np.setdiff1d(np.arange(1024),chosen)
    calibrators=np.random.default_rng(97).choice(left,size=12,replace=False)
    sequences=chosen[:args.sequences]
    before=np.load(args.reference)
    bases=before["sums"][0]
    expected=before["counts"]
    sums=np.empty((len(LAYERS),1+len(ARMS),len(sequences),2))
    support=expected[sequences,:2]
    gate_stats=np.zeros((len(LAYERS),4))
    entropy_stats=np.zeros((len(LAYERS),3))
    norm_error=0.
    archived_drift=np.zeros(2)
    random_same=np.zeros((len(LAYERS),len(SEEDS)))
    with torch.autocast("cuda",torch.bfloat16):
        index = np.arange(2*CONTEXT).reshape(2,CONTEXT)
        check = torch.as_tensor(raw[index],device="cuda")
        check_y = torch.as_tensor(raw[index+1],device="cuda")
        check_tail = evaluation_counts(sparse,bins,index)
        check_replay = Replay(model,check)
        torch.testing.assert_close(check_replay.clean,model.forward_features(check)[1],atol=0,rtol=0)
        np.testing.assert_allclose(score(model,check_replay.clean,check_y,check_tail),bases[:2,:2],rtol=1e-7,atol=1e-5)
        settings=calibrate(model,raw,calibrators)
        (args.out/"attention_calibration.json").write_text(json.dumps(settings,indent=2)+"\n")
        print("Passed clean readout, joined logits, and outcome-free entropy calibration.",flush=True)
        for start in range(0,len(sequences),2):
            seq=sequences[start:start+2]
            idx=seq[:,None]*CONTEXT+np.arange(CONTEXT)
            x=torch.as_tensor(raw[idx],device="cuda")
            y=torch.as_tensor(raw[idx+1],device="cuda")
            tail=evaluation_counts(sparse,bins,idx)
            np.testing.assert_array_equal(tail.sum(1),support[start:start+2,1])
            replay=Replay(model,x)
            original=score(model,replay.clean,y,tail)
            archived_drift=np.maximum(archived_drift,
                (np.abs(original-bases[seq,:2])/support[start:start+2].clip(1)).max(0))
            for i,layer in enumerate(LAYERS):
                block=model.layers[layer]
                cached=Readout.make(block.self_attn,block.norm1(replay.prefix[layer]),replay.rotary)
                if start==0:
                    untouched,_=cached.with_routes(cached.route,False)
                    torch.testing.assert_close(untouched,cached.read(cached.qd),atol=0,rtol=0)
                    torch.testing.assert_close(apply_layer(model,replay,layer,untouched),replay.clean,atol=0,rtol=0)
                gate=cached.gate
                gate_stats[i]+=torch.stack(((gate==1).sum(),(gate>=.999).sum(),
                    (gate.to(torch.bfloat16)==1).sum(),(gate*(1-gate)).sum())).double().cpu().numpy()
                native_h,joint_scores,_=cached.score_sample(8)
                scale=settings[layer]["scale"]
                entropy_stats[i]+=np.array([float(native_h.mean()),float(entropy(joint_scores.softmax(-1)).mean()),
                    float(entropy((joint_scores*scale).softmax(-1)).mean())])
                arms=[]
                for k,seed in enumerate(SEEDS):
                    reassigned=permute(cached.route,tail,[seed,layer,start])
                    random_same[i,k] += int((reassigned==cached.route).sum())
                    mixed,_=cached.with_routes(reassigned,False)
                    arms.append(mixed)
                    if k==0:
                        matched,error=cached.with_routes(reassigned,True)
                        norm_error=max(norm_error,error)
                arms.extend((matched,cached.joined(1.),cached.joined(scale)))
                sums[i,0,start:start+2]=original
                for j,new in enumerate(arms):
                    features=apply_layer(model,replay,layer,new)
                    values=score(model,features,y,tail)
                    sums[i,j+1,start:start+2]=values
            if start==0 or (start+2)%32==0:
                print(f"Attention bias {start+2}/{len(sequences)}",flush=True)
    assert norm_error<.01 and np.isfinite(sums).all()
    rows=summarize(sums,support)
    rows_csv(args.out/"attention_bias.csv",rows)
    np.savez_compressed(args.out/"attention_bias_sums.npz",sums=sums,sequences=sequences,support=support)
    result=dict(status="PASS",checkpoint_sha256=sha,sequences=len(sequences),tokens=int(support[:,0].sum()),
        tail_occurrences=int(support[:,1].sum()),calibration_ids=calibrators.tolist(),calibration=settings,
        holdout_entropy_order=["native","joint","joint_entropy"],
        holdout_entropy=(entropy_stats/(len(sequences)//2)).tolist(),norm_match_max_relative_error=norm_error,
        gate_stats_order=["exact_one","at_least_0.999","exact_one_after_bf16_cast","mean_gate_derivative"],
        gate_stats=(gate_stats/support[:,0].sum()).tolist(),
        random_preserved_assignment=(random_same/support[:,0].sum()).tolist(),
        native_max_abs_archived_nll_change_under_rebatch=archived_drift.tolist(),rows=rows)
    (args.out/"attention_bias.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","checkpoint","out","routes","reference"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--sequences",type=int,default=256)
    args=p.parse_args()
    if args.sequences%2 or not 4<=args.sequences<=256:
        p.error("--sequences must be even and between 4 and 256")
    run(args)
