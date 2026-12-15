"""Train one E04 Q/O adapter jointly across ranks, with disjoint language replay."""
import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

HERE = Path(__file__).resolve().parent
E03 = HERE.parent / "1202_entity_routing"
sys.path.insert(0, str(E03))
from qwen_train import DATA, LookupModel, SummaryWriter, digest, load_panel, take, val_subset
from qwen_experts import Expert, prepare_cache
from qwen_experiments import adapted, baseline, quota
from split_model import MODEL

ROOT = DATA.parent.parent / "1202_qo_training"
ARMS = ("shared", "oracle", "random_oracle")
WIKI_SCORE_START = 63


def write_json(path, payload):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def save_state(path, payload):
    temporary = path.with_suffix(".partial.pt")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def append(path, payload):
    with path.open("a") as out:
        out.write(json.dumps(payload, allow_nan=False) + "\n")


def sequence(seed, n, total):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range((total + n - 1) // n)])[:total]


def route_for(arm, families, permutation):
    if arm == "random_oracle":
        return families[permutation]
    if arm == "oracle":
        return families
    return np.zeros_like(families)


def tensor(data, device):
    return torch.as_tensor(data, device=device, dtype=torch.long)


def supervised_batch(row, wiki, positions, device):
    """Materialize truncated causal prefixes. Neither answer nor the scored Wiki token is in input."""
    entity_lengths = row["lengths"].astype(np.int64)
    wiki_lengths = positions + 1
    lengths = np.concatenate([entity_lengths, wiki_lengths])
    inputs = np.zeros((len(lengths), lengths.max()), dtype=np.int64)
    for i, length in enumerate(entity_lengths):
        inputs[i, :length] = row["input_ids"][i, :length]
    for i, length in enumerate(wiki_lengths):
        inputs[i + len(entity_lengths), :length] = wiki[i, :length]
    targets = np.concatenate([row["answer_ids"], wiki[np.arange(len(wiki)), positions + 1]])
    return tensor(inputs, device), tensor(lengths - 1, device)[:, None], tensor(targets, device), int(lengths.sum())


class TrainableReadout(nn.Module):
    """DDP owns only the adapter parameters. Each rank separately keeps its immutable reference."""
    def __init__(self, expert):
        super().__init__()
        self.expert = expert

    def forward(self, frozen, cache, native_replay, route):
        gain = self.expert.policy(cache.start)[0]
        return adapted(frozen, cache, native_replay, self.expert, route, gain)


def all_sum(value):
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def sync():
    if dist.is_initialized():
        dist.barrier()


def checked_loss_parts(logits, targets, count):
    loss = F.cross_entropy(logits, targets, reduction="none")
    return loss[:count].mean(), loss[count:].mean()


def evidence_config(args, course, lang_dir, n_train, order, wiki_order, panel_rows):
    return dict(
        schema=1, seed=args.seed, arm=args.arm, steps=args.steps, global_batch=args.global_batch,
        world_size=int(os.environ.get("WORLD_SIZE", 1)), course=str(course), course_sha256=digest(course),
        model_config_sha256=digest(MODEL / "config.json"), rank_layers=list(range(12, 18)),
        entity_train_sha256=digest(DATA / "train.npz"), entity_rows=n_train,
        wiki_sha256={k:digest(lang_dir / ("language_"+k+".npy")) for k in ("train", "dev", "test")},
        wiki_rows=panel_rows, order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
        wiki_order_sha256=hashlib.sha256(wiki_order.astype("<i8").tobytes()).hexdigest(),
        source_sha256={p.name:digest(p) for p in [Path(__file__),E03/"qwen_experts.py",E03/"qwen_experiments.py",
                      HERE.parent/"1202_twohop_sae_routing"/"a_model.py",HERE.parent/"1201_spectral_training"/"split_model.py"]},
        learning_rate=args.lr, replay_weight=args.replay_weight, weight_decay=0., maximum_gradient_norm=1.,
        loss_registry={"entity_ce":"one full-vocabulary FP32 answer CE per entity dossier",
                       "wiki_ce":"one full-vocabulary FP32 next-token CE at a uniformly sampled eligible position per train document"},
        task="direct two-hop answer at final prefix position; frozen pre-query K/V; no hints",
        sampled_wiki_targets="one target at index 64..255 per independently sampled training excerpt",
        device_type=args.device, precision="BF16 base and FP32 final full vocabulary head; TF32 disabled",
        val_every=args.val_every, val_per_combo=args.val_per_combo, final_evaluation=args.final_evaluation)


def log_step(writer, path, step, seen, prefix_seen, batch, entity, wiki, weight, grad, lr, seconds, row_ids):
    lm = (entity + wiki) / 2
    total = entity + weight * wiki
    record=dict(step=step, tokens_seen=seen, prefix_tokens_seen=prefix_seen, entity_ce=entity, wiki_ce=wiki,
                train_lm_loss=lm, total=total, grad_norm=grad, learning_rate=lr,
                step_seconds=seconds, entity_row_ids=row_ids.tolist())
    append(path, record)
    for key,value in (("train_lm_loss",lm),("train_total_loss",total),
                      ("loss_component/entity_ce_raw",entity),("loss_component/entity_ce_weighted",entity),
                      ("loss_component/wiki_ce_raw",wiki),("loss_component/wiki_ce_weighted",weight*wiki)):
        writer.add_scalar("tokens/"+key,value,seen)
        writer.add_scalar("updates/"+key,value,step)
    for key,value in (("updates/grad_norm",grad),("updates/learning_rate",lr),("progress/tokens_seen",seen),
                      ("progress/effective_tokens_per_update",2*batch),("progress/prefix_tokens",prefix_seen)):
        writer.add_scalar(key,value,step)
    writer.add_scalar("progress/optimizer_step",step,seen)
    if step<=3 or step%10==0:
        print(json.dumps({k:v for k,v in record.items() if k!="entity_row_ids"}),flush=True)
        writer.flush()


@torch.inference_mode()
def evaluate_entity(expert, frozen, panel, indices, args, rank, world, device):
    stats=torch.zeros(4,device=device,dtype=torch.float64)
    permutation=np.random.default_rng(args.seed+711).permutation(len(indices))
    routes=route_for(args.arm,panel["family_id"][indices],permutation)
    nrows=0
    records=[]
    for start in range(rank*args.eval_batch,len(indices),world*args.eval_batch):
        sel=indices[start:start+args.eval_batch]
        row=take(panel,sel)
        lens=row["lengths"].astype(np.int64)
        inp=tensor(row["input_ids"][:,:lens.max()],device)
        pos=tensor(lens-1,device)[:,None]
        cache=prepare_cache(frozen,inp,pos)
        rr=tensor(routes[start:start+len(sel)],device)[:,None]
        hidden=expert(frozen,cache,baseline(frozen,cache),rr)[:,0]
        logits=F.linear(hidden.float(),frozen.fp32_head)
        opts=tensor(row["choices"],device)
        pred=opts.gather(1,logits.gather(1,opts).argmax(1,keepdim=True))[:,0]
        gold=tensor(row["answer_ids"],device)
        right=pred==gold
        rare=tensor(row["frequency"],device)==1
        stats+=torch.stack([right.sum(),right.new_tensor(right.numel(),dtype=torch.long),(right&rare).sum(),rare.sum()])
        records.extend(zip(sel.tolist(),pred.tolist(),gold.tolist(),row["frequency"].tolist()))
        nrows+=len(sel)
    counts=all_sum(stats).tolist()
    return {"all_accuracy":counts[0]/counts[1],"all_count":int(counts[1]),
            "rare_accuracy":counts[2]/counts[3],"rare_count":int(counts[3])}, records


@torch.inference_mode()
def evaluate_language(expert, frozen, documents, indices, args, rank, world, device, full, output_file=None):
    rows=[]
    total=torch.zeros(2,device=device,dtype=torch.float64)
    for start in range(rank,len(indices),world):
        ix=int(indices[start]);tokens=tensor(np.array(documents[ix:ix+1]),device)
        pp=torch.arange(WIKI_SCORE_START,255,1 if full else 24,device=device)[None]
        cache=prepare_cache(frozen,tokens,pp)
        # Wikipedia has no task-family labels. For leaf diagnostics use deterministic,
        # label-free uniform traffic fixed by document and position for both routed arms.
        routes=(pp+ix)%4 if args.arm!="shared" else torch.zeros_like(pp)
        h=expert(frozen,cache,baseline(frozen,cache),routes)
        doc_nll=torch.zeros((),device=device,dtype=torch.float64)
        for off in range(0,pp.shape[1],16):
            target=tokens.gather(1,pp[:,off:off+16]+1).reshape(-1)
            logits=F.linear(h[:,off:off+16].float(),frozen.fp32_head).reshape(len(target),-1)
            doc_nll+=F.cross_entropy(logits,target,reduction="sum").double()
            total[1]+=len(target)
        total[0]+=doc_nll
        rows.append((ix,float(doc_nll)/pp.shape[1]))
    if output_file is not None:
        with output_file.open("w") as f:
            w=csv.writer(f);w.writerow(("row","nll"));w.writerows(rows)
    nll,count=all_sum(total).tolist()
    return {"nll":nll/count,"tokens":int(count)}


def cli():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--language-dir",type=Path,default=ROOT/"data")
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--course",type=Path)
    parser.add_argument("--arm",choices=ARMS,default="shared")
    parser.add_argument("--steps",type=int,default=400)
    parser.add_argument("--global-batch",type=int,default=32)
    parser.add_argument("--lr",type=float,default=.0007)
    parser.add_argument("--replay-weight",type=float,default=.5)
    parser.add_argument("--save-every",type=int,default=50)
    parser.add_argument("--val-every",type=int,default=50)
    parser.add_argument("--val-per-combo",type=int,default=16)
    parser.add_argument("--eval-batch",type=int,default=8)
    parser.add_argument("--stop-after",type=int,help="orderly checkpoint/exit during resume testing")
    parser.add_argument("--require-world-size",type=int,default=4)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--final-evaluation",choices=("full","smoke"),default="full")
    return parser.parse_args()


def main():
    args=cli()
    rank=int(os.environ.get("RANK",0));local=int(os.environ.get("LOCAL_RANK",0));world=int(os.environ.get("WORLD_SIZE",1))
    if world!=args.require_world_size or args.global_batch%world or args.global_batch<world:
        raise ValueError("world size and global batch do not agree with launch")
    if min(args.steps,args.val_every,args.save_every,args.eval_batch,args.val_per_combo)<1:
        raise ValueError("step, evaluation and checkpoint sizes must be positive")
    torch.set_num_threads(1 if world>1 else 2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.device=="cuda":
        torch.cuda.set_device(local)
    device=torch.device("cuda",local) if args.device=="cuda" else torch.device("cpu")
    if world>1:
        dist.init_process_group("nccl" if device.type=="cuda" else "gloo",timeout=timedelta(minutes=20))
    try:
        run_training(args,rank,world,device)
    finally:
        if dist.is_initialized():dist.destroy_process_group()


def run_training(args,rank,world,device):
    folder=args.run_dir
    folder.mkdir(exist_ok=True,parents=True)
    course=args.course or DATA.parent/"results"/"qwen"/("course_"+str(args.seed))/"adapter.pt"
    course_result=json.loads((course.parent/"result.json").read_text())
    if not course_result["gate"] or course_result["checkpoint_sha256"]!=digest(course):
        raise RuntimeError("input course gate or hash failed")
    train=load_panel("train");val=load_panel("val")
    language={k:np.load(args.language_dir/("language_"+k+".npy"),mmap_mode="r",allow_pickle=False) for k in ("train","dev","test")}
    if any(x.ndim!=2 or x.shape[1]!=256 for x in language.values()):
        raise ValueError("language panel shape changed")
    total=args.steps*args.global_batch
    order=sequence(args.seed+91800,len(train["labels"]),total)
    wiki_order=sequence(args.seed+83003,len(language["train"]),total)
    pos_order=np.random.default_rng(args.seed+98001).integers(WIKI_SCORE_START,255,size=total)
    with (args.language_dir/"language_dev_rows.csv").open() as f:
        domains=np.array([int(row["domain"]) for row in csv.DictReader(f)])
    if len(domains)!=len(language["dev"]) or len(np.unique(domains))!=9:
        raise ValueError("development domain metadata does not match the text")
    wiki_dev_probe=np.concatenate([np.flatnonzero(domains==d)[:1] for d in np.unique(domains)])
    cfg=evidence_config(args,course,args.language_dir,len(train["labels"]),order,wiki_order,{k:len(v) for k,v in language.items()})
    if rank==0:
        if (folder/"config.json").exists() and json.loads((folder/"config.json").read_text())!=cfg:
            raise RuntimeError("existing run directory holds a different configuration")
        write_json(folder/"config.json",cfg)
    devname=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"
    write_json(folder/f"rank_{rank}.json",dict(rank=rank,world=world,device=str(device),device_name=devname,
               visible=os.environ.get("CUDA_VISIBLE_DEVICES"),host=socket.gethostname(),pid=os.getpid()))
    sync()
    frozen=LookupModel.from_checkpoint(course,device=device).eval()
    if any(p.requires_grad for p in frozen.parameters()): raise RuntimeError("reference should be frozen")
    wrapper=TrainableReadout(Expert(args.arm,args.seed).to(device))
    if quota(wrapper.expert)["per_item_task_active"]!=155692:raise AssertionError("adapter size drift")
    params=list(wrapper.parameters())
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.)
    cp=folder/"checkpoint.pt";step=seen=prefix_seen=0
    if cp.exists():
        state=torch.load(cp,map_location=device,weights_only=False)
        if state["config"]!=cfg:raise RuntimeError("checkpoint lineage mismatch")
        wrapper.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        step=state["step"];seen=state["tokens_seen"];prefix_seen=state["prefix_tokens"]
    model=DistributedDataParallel(wrapper,device_ids=[device.index] if device.type=="cuda" else None,
                                  broadcast_buffers=False,find_unused_parameters=args.arm!="shared") if world>1 else wrapper
    writer=None
    if rank==0:
        for filename in ("train.jsonl","validation.jsonl"):
            path=folder/filename
            if path.exists():
                retained=[]
                for line in path.read_text().splitlines():
                    try:item=json.loads(line)
                    except json.JSONDecodeError:break
                    if item["step"]<=step:retained.append(line)
                path.write_text("".join(x+"\n" for x in retained))
        writer=SummaryWriter(folder/"tensorboard",filename_suffix=f".from{step}")
    local_batch=args.global_batch//world
    devset=val_subset(val,args.val_per_combo)
    def checkpoint():
        if rank==0:
            save_state(cp,dict(config=cfg,model=wrapper.state_dict(),optimizer=opt.state_dict(),step=step,tokens_seen=seen,prefix_tokens=prefix_seen))
            writer.flush()
        sync()
    try:
        while step<args.steps:
            started=time.monotonic()
            begin=step*args.global_batch
            local=slice(begin+rank*local_batch,begin+(rank+1)*local_batch)
            global_data=order[begin:begin+args.global_batch]
            permutation=np.random.default_rng(args.seed+42101+step).permutation(args.global_batch)
            routes=route_for(args.arm,train["family_id"][global_data],permutation)[rank*local_batch:(rank+1)*local_batch]
            wk=wiki_order[local];wp=pos_order[local]
            row=take(train,order[local])
            inp,pos,target,prefixes=supervised_batch(row,language["train"][wk],wp,device)
            ww=(wk+wp)%4 if args.arm!="shared" else np.zeros_like(wk)
            rr=tensor(np.concatenate([routes,ww]),device)[:,None]
            cache=prepare_cache(frozen,inp,pos);native_replay=baseline(frozen,cache)
            hidden=model(frozen,cache,native_replay,rr)[:,0]
            if step==0 and not torch.equal(hidden,cache.native[:,0].float()):
                raise AssertionError("zero adapter does not reproduce the full course hidden state")
            logits=F.linear(hidden.float(),frozen.fp32_head)
            entity,wiki=checked_loss_parts(logits,target,local_batch)
            objective=entity+args.replay_weight*wiki
            if not torch.isfinite(objective):raise FloatingPointError("nonfinite training objective")
            opt.zero_grad(set_to_none=True);objective.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            if not grad>0:raise RuntimeError("zero adapter gradient")
            opt.step();step+=1
            sums=all_sum(torch.tensor([entity.item()*local_batch,wiki.item()*local_batch,prefixes],dtype=torch.float64,device=device)).tolist()
            seen+=2*args.global_batch;prefix_seen+=int(sums[2])
            if rank==0:
                log_step(writer,folder/"train.jsonl",step,seen,prefix_seen,args.global_batch,sums[0]/args.global_batch,sums[1]/args.global_batch,args.replay_weight,grad,args.lr,time.monotonic()-started,global_data)
            if step%args.val_every==0 or step==args.steps:
                v,_=evaluate_entity(wrapper,frozen,val,devset,args,rank,world,device)
                w=evaluate_language(wrapper,frozen,language["dev"],wiki_dev_probe,args,rank,world,device,False)
                if rank==0:
                    append(folder/"validation.jsonl",dict(step=step,entity=v,wikipedia_dev=w))
                    writer.add_scalar("valid/rare_accuracy",v["rare_accuracy"],seen)
                    writer.add_scalar("valid/wiki_nll",w["nll"],seen)
            if step==1 or step%args.save_every==0 or step==args.steps or step==args.stop_after:
                checkpoint()
            if step==args.stop_after:return
        final={}
        # Save every prediction so counterfactual pair accuracy is auditable without rerunning.
        variants=("orig","key_edit","matched_ctrl_orig","matched_ctrl_edit") if args.final_evaluation=="full" else ("orig","key_edit")
        for d in ((0,128,256) if args.final_evaluation=="full" else (0,)):
            for variant in variants:
                panel=load_panel("test",variant,d)
                ix=np.arange(len(panel["labels"])) if args.final_evaluation=="full" else val_subset(panel,1)
                metric,records=evaluate_entity(wrapper,frozen,panel,ix,args,rank,world,device)
                name=f"d{d}_{variant}";final[name]=metric
                with (folder/f"test_{name}_rank{rank}.csv").open("w") as f:
                    writer_csv=csv.writer(f);writer_csv.writerow(("row","prediction","gold","frequency"));writer_csv.writerows(records)
        wiki=language["test"]
        held=np.arange(len(wiki)) if args.final_evaluation=="full" else np.arange(min(4,len(wiki)))
        final["wikipedia"]=evaluate_language(wrapper,frozen,wiki,held,args,rank,world,device,args.final_evaluation=="full",folder/f"wiki_test_rank{rank}.csv")
        sync()
        if rank==0:
            for d in ((0,128,256) if args.final_evaluation=="full" else (0,)):
                for a,b,metric in (("orig","key_edit","key_dual"),("matched_ctrl_orig","matched_ctrl_edit","irrelevant_dual")):
                    if a not in variants or b not in variants:continue
                    def indexes(v):
                        ans={}
                        for k in range(world):
                            with (folder/f"test_d{d}_{v}_rank{k}.csv").open() as f:
                                for rec in csv.DictReader(f):
                                    if int(rec["frequency"])==1:ans[int(rec["row"])]=int(rec["prediction"])==int(rec["gold"])
                        return ans
                    left,right=indexes(a),indexes(b)
                    if left.keys()!=right.keys():raise AssertionError("unpaired test rows")
                    final[f"d{d}_rare_{metric}"]=sum(left[j] and right[j] for j in left)/len(left)
            write_json(folder/"complete.json",dict(step=step,tokens_seen=seen,prefix_tokens=prefix_seen,
                       checkpoint_sha256=digest(cp),fresh_train_end=step==args.steps,metrics=final))
    finally:
        if writer is not None:writer.close()


if __name__=="__main__":
    main()
