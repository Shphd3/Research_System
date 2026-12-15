"""LiShang Experiment 1 on ACP. Upstream source pinned at 39db17d."""

import argparse
import contextlib
import glob
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, asdict

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint


SAE_GROUPS = ("sae_rare", "sae_rare_matched", "sae_control")


def load_sae_masks(path, data_dir, shape):
    with open(os.path.join(data_dir, "manifest.json"), "rb") as f:
        manifest = hashlib.sha256(f.read()).hexdigest()
    with np.load(path, allow_pickle=False) as labels:
        if labels["data_manifest_sha256"].item() != manifest:
            raise ValueError("Teacher SAE labels belong to a different corpus manifest")
        masks = labels["masks"]
    if masks.shape != shape or masks.dtype != np.uint8:
        raise ValueError(f"Unexpected teacher SAE mask shape or dtype: {masks.shape} {masks.dtype}")
    return masks


# =============================================================================
# 1. The model
# =============================================================================

@dataclass
class Config:
    vocab_size: int = 50257      # GPT-2 tokenizer
    d_model: int = 1024          # width d
    context: int = 4096          # context length n
    ff_mult: int = 4             # feed-forward width = ff_mult * d
    eot_token: int = 50256       # GPT-2 end-of-text; marks the start of a document
    document_mask: bool = True   # a token reads only tokens of its own document
    init_std: float = 0.02       # start value for most weights
    init_std_out: float = 0.005  # start value for W_O and W_2

    def to_dict(self):
        return asdict(self)


def document_ids_and_positions(idx: torch.Tensor, eot_token: int):
    """For a batch of token ids (B, n) return, per token,
    the index of its document inside the sequence and its position inside
    that document.

    An end-of-text token is the first token of its document. Tokens before
    the first end-of-text token belong to a document that started in an
    earlier sequence; they get document 0 and positions counted from the
    start of the sequence.
    """
    B, n = idx.shape
    is_start = idx == eot_token
    doc = torch.cumsum(is_start.to(torch.int32), dim=1)                 # (B, n)
    ar = torch.arange(n, device=idx.device).expand(B, n)
    start_index = torch.where(is_start, ar, torch.zeros_like(ar))
    start_index = torch.cummax(start_index, dim=1).values               # index of the document's first token
    pos = ar - start_index                                              # 0 at the document start
    return doc, pos


def build_attention_mask(doc: torch.Tensor, use_document_mask: bool) -> torch.Tensor:
    """Boolean mask (B, 1, n, n). True means token i (row) may read token j (column)."""
    B, n = doc.shape
    causal = torch.ones(n, n, dtype=torch.bool, device=doc.device).tril_()
    if not use_document_mask:
        return causal.view(1, 1, n, n).expand(B, 1, n, n)
    same_doc = doc.unsqueeze(2) == doc.unsqueeze(1)                     # (B, n, n)
    return (same_doc & causal).unsqueeze(1)


class LoopedLayer(nn.Module):
    """The one layer B_theta: one attention head, then the feed-forward part.
    12 * d * d weights in its six matrices, no biases."""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.ln_a = nn.LayerNorm(d)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.ln_m = nn.LayerNorm(d)
        self.w_1 = nn.Linear(d, cfg.ff_mult * d, bias=False)
        self.w_2 = nn.Linear(cfg.ff_mult * d, d, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor, collect: list = None) -> torch.Tensor:
        u = self.ln_a(h)
        # One attention head: add a head axis of size 1.
        q = self.w_q(u).unsqueeze(1)
        k = self.w_k(u).unsqueeze(1)
        v = self.w_v(u).unsqueeze(1)
        if collect is not None:                 # the KV cache of this loop
            collect.append((k.squeeze(1), v.squeeze(1)))
        if hasattr(F, "scaled_dot_product_attention"):
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:  # older PyTorch
            s = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
            s = s.masked_fill(~mask, float("-inf"))
            a = torch.softmax(s, dim=-1) @ v
        m = h + self.w_o(a.squeeze(1))
        return m + self.w_2(F.gelu(self.w_1(self.ln_m(m))))


class LoopedTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.checkpoint_from = None
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)      # E
        self.pos_emb = nn.Embedding(cfg.context, d)         # p, indexed by position inside the document
        self.layer = LoopedLayer(cfg)                       # used on every loop
        self.ln_o = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)  # its own V x d matrix, not tied to E
        self._init_weights()

    def _init_weights(self):
        std = self.cfg.init_std
        for w in (self.tok_emb.weight, self.pos_emb.weight, self.head.weight,
                  self.layer.w_q.weight, self.layer.w_k.weight, self.layer.w_v.weight,
                  self.layer.w_1.weight):
            nn.init.normal_(w, mean=0.0, std=std)
        for w in (self.layer.w_o.weight, self.layer.w_2.weight):
            nn.init.normal_(w, mean=0.0, std=self.cfg.init_std_out)

    def num_weights(self) -> dict:
        count = lambda m: sum(p.numel() for p in m.parameters())
        ln = count(self.layer.ln_a) + count(self.layer.ln_m) + count(self.ln_o)
        parts = {
            "layer": count(self.layer) - count(self.layer.ln_a) - count(self.layer.ln_m),
            "embedding": count(self.tok_emb),
            "output": count(self.head),
            "positions": count(self.pos_emb),
            "normalizations": ln,
        }
        parts["total"] = sum(parts.values())
        return parts

    def states(self, idx: torch.Tensor, loops: int, collect: list = None) -> torch.Tensor:
        """Run the embedding and the R loops. Returns the final states (B, n, d).
        With a list in `collect`, the keys and values of each loop are appended to it."""
        assert loops >= 1
        B, n = idx.shape
        assert n <= self.cfg.context, "sequence longer than the context"
        doc, pos = document_ids_and_positions(idx, self.cfg.eot_token)
        if not self.cfg.document_mask:
            pos = torch.arange(n, device=idx.device).expand(B, n)
        mask = build_attention_mask(doc, self.cfg.document_mask)

        h = self.tok_emb(idx) + self.pos_emb(pos)
        for _ in range(loops):
            if (self.training and torch.is_grad_enabled() and collect is None
                    and self.checkpoint_from is not None and loops >= self.checkpoint_from):
                h = checkpoint(self.layer, h, mask, use_reentrant=False, preserve_rng_state=False)
            else:
                h = self.layer(h, mask, collect)
        return h

    def forward(self, idx: torch.Tensor, loops: int, targets: torch.Tensor = None):
        """idx: (B, n) token ids. loops: R, how many times the layer runs.
        Returns logits (B, n, V), or with targets the pair
        (sum of the per-token losses, number of tokens)."""
        h = self.states(idx, loops)
        logits = self.head(self.ln_o(h))
        if targets is None:
            return logits
        loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   targets.reshape(-1), reduction="sum")
        return loss_sum, targets.numel()

# =============================================================================
# 3. Reading the token files as sequences
# =============================================================================
#
# Sequence k of a file is tokens [k*n, k*n + n + 1): n input tokens and the one
# token after them, which is the last target. Sequences are numbered across the
# files in manifest order, so a run can stop and continue at the same place.

class TokenSequences:
    def __init__(self, data_dir: str, split: str, context: int, limit: int = None):
        with open(os.path.join(data_dir, "manifest.json")) as f:
            self.manifest = json.load(f)
        self.context = context
        self.dir = os.path.join(data_dir, split)
        self.files, self.counts = [], []
        for entry in self.manifest[split]["files"]:
            size = os.path.getsize(os.path.join(self.dir, entry["file"]))
            assert size == 2 * entry["tokens"], \
                f"{entry['file']}: {size} bytes, expected {2 * entry['tokens']}. Run prepare again."
            n_seq = (entry["tokens"] - 1) // context
            if n_seq > 0:
                self.files.append(entry["file"])
                self.counts.append(n_seq)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])
        self.total = int(self.offsets[-1])
        if limit is not None:
            assert self.total >= limit, f"{split}: {self.total} sequences, need {limit}"
            self.total = limit
        self._maps = {}

    def __len__(self):
        return self.total

    def _map(self, i):
        if i not in self._maps:
            if len(self._maps) > 64:            # keep few files open
                self._maps.clear()
            self._maps[i] = np.memmap(os.path.join(self.dir, self.files[i]),
                                      dtype=np.uint16, mode="r")
        return self._maps[i]

    def get(self, seq_ids):
        """seq_ids: iterable of sequence numbers. Returns int64 tensor (len, context + 1)."""
        n = self.context
        out = np.empty((len(seq_ids), n + 1), dtype=np.int64)
        for row, s in enumerate(seq_ids):
            s = int(s) % self.total
            f = int(np.searchsorted(self.offsets, s, side="right") - 1)
            k = s - int(self.offsets[f])
            out[row] = self._map(f)[k * n: k * n + n + 1]
        return torch.from_numpy(out)


def train_batch(seqs: TokenSequences, micro_step: int, rank: int, world: int, micro_batch: int):
    """The sequences rank `rank` reads at global micro-step `micro_step`.
    Every sequence is read by exactly one rank at one micro-step."""
    base = (micro_step * world + rank) * micro_batch
    return seqs.get(range(base, base + micro_batch))

# =============================================================================
# 4. Training, held-out loss, and the rule that adds a loop
# =============================================================================

def spectrum_stats(eigenvalues: torch.Tensor) -> dict:
    """Summary of a variance spectrum (largest first)."""
    lam = eigenvalues.clamp(min=0)
    p = lam / lam.sum().clamp(min=1e-30)
    nz = p[p > 0]
    cum = torch.cumsum(p, 0)
    return {
        "erank": float(torch.exp(-(nz * nz.log()).sum())),          # effective number of directions
        "top1": float(p[0]),                                         # share of variance in the first direction
        "dim90": int((cum < 0.9).sum()) + 1,                         # directions needed for 90% of the variance
    }


def subspace_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """a, b: (k, d) with orthonormal rows. 1 = the same k-dimensional subspace, 0 = orthogonal."""
    return float((a @ b.T).pow(2).sum() / a.shape[0])


class LatentSVD:
    """SVD of the KV cache, the final state and the layer's matrices.

    For the keys and the values of every loop, and for the final state, the
    token vectors of a fixed set of held-out sequences are stacked into one
    matrix X (tokens x d). X is centered and its SVD is taken through the
    d x d covariance: the eigenvalues are the squared singular values divided
    by the number of tokens, the eigenvectors are the right singular vectors,
    which are the directions in the latent space.
    """

    def __init__(self, model, seqs, args, device, autocast, out_dir):
        self.model, self.args, self.device, self.autocast = model, args, device, autocast
        self.tokens = seqs.get(range(min(args.svd_sequences, len(seqs))))[:, :-1]
        self.dir = os.path.join(out_dir, "svd")
        os.makedirs(self.dir, exist_ok=True)
        self.previous = {}       # tag -> leading directions at the last measurement

    @torch.no_grad()
    def measure(self, step: int, loops: int) -> dict:
        """Returns {group: {metric name: value}} and writes svd/stepNNNNNNNN.pt."""
        model, d, k = self.model, self.model.cfg.d_model, self.args.svd_top
        model.eval()
        include_query = getattr(self.args, "measure_query_svd", False)
        kinds = ("key", "val", "query") if include_query else ("key", "val")
        tags = [f"{kind}_r{r}" for kind in kinds for r in range(1, loops + 1)] + ["final"]
        gram = {t: torch.zeros(d, d, dtype=torch.float64) for t in tags}      # summed on the CPU in 64 bits
        total = {t: torch.zeros(d, dtype=torch.float64) for t in tags}
        count = 0
        for i in range(0, self.tokens.shape[0], 4):
            idx = self.tokens[i:i + 4].to(self.device)
            kv, queries = [], []
            with contextlib.ExitStack() as context:
                if include_query:
                    hook = model.layer.w_q.register_forward_hook(lambda _m, _inputs, q: queries.append(q))
                    context.callback(hook.remove)
                context.enter_context(self.autocast())
                h = model.states(idx, loops, collect=kv)
            parts = {"final": h}
            for r, (key, val) in enumerate(kv, start=1):
                parts[f"key_r{r}"], parts[f"val_r{r}"] = key, val
            if include_query:
                assert len(queries) == loops
                parts.update({f"query_r{r}": q for r, q in enumerate(queries, start=1)})
            for t, x in parts.items():
                x = x.reshape(-1, d).float()
                gram[t] += (x.T @ x).double().cpu()
                total[t] += x.sum(0).double().cpu()
            count += idx.numel()
        model.train()

        saved = {"step": step, "loops": loops, "tokens": count, "activations": {}, "weights": {}}
        groups = {"svd_key": {}, "svd_val": {}, "svd_other": {}}
        directions = {}
        for t in tags:
            mean = total[t] / count
            second = gram[t] / count
            cov = second - torch.outer(mean, mean)
            lam, vec = torch.linalg.eigh(cov)                 # ascending
            lam, vec = lam.flip(0), vec.flip(1)
            top = vec[:, :k].T.contiguous()                   # (k, d) leading directions
            directions[t] = top
            stats = spectrum_stats(lam)
            stats["mean_share"] = float(mean.pow(2).sum() / second.diagonal().sum())
            if t in self.previous:                            # how far the directions moved since last time
                stats["overlap_prev"] = subspace_overlap(top, self.previous[t])
            group = "svd_key" if t.startswith("key") else "svd_val" if t.startswith("val") else "svd_other"
            for name, value in stats.items():
                groups[group][f"svd/{t}/{name}"] = value
            saved["activations"][t] = {"eigenvalues": lam.float(), "directions": top.float(),
                                       "mean": mean.float()}
        # the same loop's directions against the loop before, and keys against values
        for r in range(2, loops + 1):
            for kind in kinds:
                group = "svd_other" if kind == "query" else f"svd_{kind}"
                groups[group][f"svd/{kind}_r{r}/overlap_loop_before"] = subspace_overlap(
                    directions[f"{kind}_r{r}"], directions[f"{kind}_r{r - 1}"])
        for r in range(1, loops + 1):
            groups["svd_key"][f"svd/key_r{r}/overlap_with_values"] = subspace_overlap(
                directions[f"key_r{r}"], directions[f"val_r{r}"])
        self.previous = directions

        # the layer's own matrices
        layer = model.layer
        for name, w in (("w_q", layer.w_q), ("w_k", layer.w_k), ("w_v", layer.w_v),
                        ("w_o", layer.w_o), ("w_1", layer.w_1), ("w_2", layer.w_2)):
            u, sv, vh = torch.linalg.svd(w.weight.detach().double().cpu(), full_matrices=False)
            stats = spectrum_stats(sv.pow(2))
            groups["svd_other"][f"svd/{name}/erank"] = stats["erank"]
            groups["svd_other"][f"svd/{name}/top_singular_value"] = float(sv[0])
            saved["weights"][name] = {"singular_values": sv.float(),
                                      "input_directions": vh[:k].float().contiguous()}
            if include_query:
                saved["weights"][name]["output_directions"] = u[:, :k].T.float().contiguous()
        destination = os.path.join(self.dir, f"step{step:08d}.pt")
        torch.save(saved, destination + ".tmp")
        os.replace(destination + ".tmp", destination)
        return groups


def train_parser():
    ap = argparse.ArgumentParser(prog="experiment1.py")
    # where
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bootstrap_data_dir")
    ap.add_argument("--bootstrap_ready")
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    # model
    ap.add_argument("--d_model", type=int, default=1024)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--vocab_size", type=int, default=50257)
    ap.add_argument("--eot_token", type=int, default=50256)
    ap.add_argument("--no_document_mask", action="store_true")
    # optimization
    ap.add_argument("--batch_size", type=int, default=64, help="sequences per step, all cards together")
    ap.add_argument("--micro_batch", type=int, default=16, help="sequences per card per forward pass")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "none"])
    ap.add_argument("--seed", type=int, default=0)
    # growing the loops
    ap.add_argument("--start_loops", type=int, default=1)
    ap.add_argument("--max_loops", type=int, default=16)
    ap.add_argument("--no_grow", action="store_true", help="keep R fixed")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--window", type=int, default=5000)
    ap.add_argument("--margin", type=float, default=0.01, help="nats per token")
    ap.add_argument("--min_stage_steps", type=int, default=10000)
    ap.add_argument("--ramp_steps", type=int, default=500, help="learning-rate ramp after a loop is added")
    ap.add_argument("--ramp_start", type=float, default=0.1)
    ap.add_argument("--heldout_sequences", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps of this launch (0 = no limit)")
    # records
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--no_svd", action="store_true", help="skip the SVD of the KV cache and the matrices")
    ap.add_argument("--svd_sequences", type=int, default=32, help="held-out sequences used for the SVD")
    ap.add_argument("--svd_top", type=int, default=32, help="leading directions kept and compared")
    ap.add_argument("--ckpt_every", type=int, default=10, help="steps between rolling checkpoints")
    ap.add_argument("--ckpt_keep", type=int, default=3, help="rolling checkpoints kept on disk (0 = keep all)")
    ap.add_argument("--target_step", type=int, default=0)
    ap.add_argument("--branch_from_step", type=int, default=None)
    ap.add_argument("--eval_on_start", action="store_true")
    ap.add_argument("--measure_query_svd", action="store_true")
    ap.add_argument("--pin_eval_checkpoints", action="store_true")
    ap.add_argument("--checkpoint_from", type=int, default=4)
    ap.add_argument("--heldout_sae_labels", default="", help="Optional frozen teacher SAE labels for held-out metrics")
    hardware = ap.add_mutually_exclusive_group()
    hardware.add_argument("--require_h100_per_node", type=int, choices=(0, 1, 2), default=0)
    hardware.add_argument("--require_rtx5090", action="store_true")
    return ap


def train_main(argv):
    args = train_parser().parse_args(argv)

    # ---- cards ----
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    ddp = world > 1
    use_cuda = torch.cuda.is_available()
    if ddp:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    main_proc = rank == 0
    if use_cuda:
        torch.cuda.set_device(device)
    if args.require_h100_per_node or args.require_rtx5090:
        gpu = torch.cuda.get_device_properties(device)
        if args.require_rtx5090:
            assert world in (2, 4) and world == torch.cuda.device_count()
            assert "RTX 5090" in gpu.name and (gpu.major, gpu.minor) == (12, 0), gpu
            assert gpu.total_memory >= 30 * 2**30 and torch.cuda.is_bf16_supported(), gpu
        else:
            assert world == 2 * args.require_h100_per_node
            assert torch.cuda.device_count() == args.require_h100_per_node and "H100" in gpu.name
            assert "MIG" not in gpu.name and gpu.total_memory >= 75 * 2**30
        check = torch.tensor(float(rank + 1), device=device)
        dist.all_reduce(check)
        assert check.item() == world * (world + 1) / 2, check
        import socket
        print(f"Verified all-reduce on {socket.gethostname()} rank {rank}: {gpu.name} {gpu.total_memory}", flush=True)

    per_card = args.batch_size // world
    assert per_card * world == args.batch_size, "batch_size must divide evenly over the cards"
    accum = per_card // args.micro_batch
    assert accum * args.micro_batch == per_card, "micro_batch must divide batch_size / cards"

    torch.manual_seed(args.seed)
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ---- model ----
    cfg = Config(vocab_size=args.vocab_size, d_model=args.d_model, context=args.context,
                 eot_token=args.eot_token, document_mask=not args.no_document_mask)
    model = LoopedTransformer(cfg).to(device)
    model.checkpoint_from = args.checkpoint_from
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps)

    # ---- run state ----
    state = {
        "step": 0,            # optimizer steps so far
        "micro_step": 0,      # position in the training data
        "loops": args.start_loops,
        "stage_step": 0,      # steps since R last changed
        "stage": 1,           # 1 for the first value of R, then 2, 3, ...
        "history": {},        # stage_step -> held-out loss, this stage
        "plateaus": {},       # R -> L*(R)
        "finished": None,
    }
    if args.resume:
        try:
            ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        except TypeError:                       # older PyTorch has no weights_only
            ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state.update(ck["state"])
        state["history"] = {int(k): v for k, v in state["history"].items()}
        state["plateaus"] = {int(k): v for k, v in state["plateaus"].items()}
        if os.path.dirname(os.path.abspath(args.resume)) != os.path.abspath(args.out_dir):
            state["finished"] = None
    launch_step = state["step"]
    if args.target_step and launch_step >= args.target_step:
        state["finished"] = "target update reached"

    net = model
    if ddp:
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if use_cuda else None)

    amp_on = args.amp == "bf16"
    def autocast():
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on)

    # ---- data ----
    bootstrap = bool(args.bootstrap_data_dir)
    if bootstrap and not args.bootstrap_ready:
        raise ValueError("--bootstrap_ready is required with --bootstrap_data_dir")
    initial_data = args.bootstrap_data_dir or args.data_dir
    train_seqs = TokenSequences(initial_data, "train", args.context)
    held_seqs = TokenSequences(initial_data, "heldout", args.context, limit=args.heldout_sequences)
    tokens_per_step = args.batch_size * args.context
    group_path = os.path.join(initial_data, "target_groups.npy")
    group_ids = torch.as_tensor(np.load(group_path), device=device) if os.path.isfile(group_path) else None
    if args.require_h100_per_node or args.require_rtx5090:
        assert group_ids is not None, group_path
    eval_tail = {}
    group_names = ("low", "mid", "high", "unseen", "document_separator")
    sae_masks = None
    micro_steps_per_pass = len(train_seqs) // (world * args.micro_batch)   # one pass over the training text

    # ---- records ----
    log_file = None
    token_writer = update_writer = None
    if main_proc:
        os.makedirs(args.out_dir, exist_ok=True)
        log_file = open(os.path.join(args.out_dir, "log.jsonl"), "a")
        from torch.utils.tensorboard import SummaryWriter
        segment = f"from_{launch_step:08d}_{time.time_ns()}"
        tb = os.path.join(args.out_dir, "tensorboard", segment)
        token_writer = SummaryWriter(os.path.join(tb, "tokens"), flush_secs=30)
        update_writer = SummaryWriter(os.path.join(tb, "updates"), flush_secs=30)
        sizes = model.num_weights()
        print(f"weights: {sizes}")
        print(f"cards: {world}, sequences per card per step: {per_card} "
              f"({accum} x {args.micro_batch}), tokens per step: {tokens_per_step}")
        print(f"training sequences: {len(train_seqs)}, held-out sequences: {len(held_seqs)}")
        with open(os.path.join(args.out_dir, "config.json"), "w") as f:
            json.dump({"args": vars(args), "model": cfg.to_dict(), "weights": sizes,
                       "cards": world}, f, indent=1)

    def record(kind, values):
        if not main_proc:
            return
        completed = state["step"] * tokens_per_step
        row = {"kind": kind, "step": state["step"], "tokens": completed,
               "loops": state["loops"], "stage_step": state["stage_step"],
               "segment": segment, "time": time.time(), **values}
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()
        if kind == "train":
            loss = values["train/loss"]
            token_writer.add_scalar("tokens/train_lm_loss", loss, completed)
            token_writer.add_scalar("tokens/train_total_loss", loss, completed)
            token_writer.add_scalar("progress/optimizer_step", state["step"], completed)
            update_writer.add_scalar("updates/train_lm_loss", loss, state["step"])
            update_writer.add_scalar("updates/learning_rate", values["train/lr"], state["step"])
            update_writer.add_scalar("progress/tokens_seen", completed, state["step"])
            update_writer.add_scalar("progress/effective_tokens_per_update", tokens_per_step, state["step"])
        for key, val in values.items():
            if isinstance(val, (int, float)) and math.isfinite(val):
                token_writer.add_scalar(key, val, completed)

    def save(name):
        if not main_proc:
            return
        path = os.path.join(args.out_dir, name)
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "state": state, "config": cfg.to_dict(), "args": vars(args)}, tmp)
        os.replace(tmp, path)
        token_writer.flush()
        update_writer.flush()
        return path

    def save_rolling():
        if not main_proc:
            return
        path = save(f"ckpt_step{state['step']:08d}.pt")
        if args.pin_eval_checkpoints and state["stage_step"] % args.eval_every == 0:
            keep_dir = os.path.join(args.out_dir, "eval_checkpoints")
            os.makedirs(keep_dir, exist_ok=True)
            kept = os.path.join(keep_dir, os.path.basename(path))
            temp_kept = kept + ".tmp"
            if os.path.lexists(temp_kept):
                os.unlink(temp_kept)
            os.link(path, temp_kept)
            os.replace(temp_kept, kept)
        latest = os.path.join(args.out_dir, "latest.pt")
        temp_link = latest + ".tmp"
        if os.path.lexists(temp_link):
            os.remove(temp_link)
        os.symlink(os.path.basename(path), temp_link)
        os.replace(temp_link, latest)
        if args.ckpt_keep > 0:
            old = sorted(glob.glob(os.path.join(args.out_dir, "ckpt_step*.pt")))
            for p in old[:-args.ckpt_keep]:
                os.remove(p)

    svd = None
    if main_proc and not args.no_svd:
        svd = LatentSVD(model, held_seqs, args, device, autocast, args.out_dir)

    def measure_svd():
        if svd is None:
            return
        try:
            for group, values in svd.measure(state["step"], state["loops"]).items():
                record(group, values)
        except Exception as error:              # never let the measurement stop the training
            print(f"warning: SVD measurement failed at step {state['step']}: {error!r}", flush=True)
            model.train()

    def learning_rate():
        lr = args.lr
        if state["step"] < args.warmup_steps:
            lr = args.lr * (state["step"] + 1) / args.warmup_steps
        else:
            ramp_step = None
            if args.branch_from_step is not None:
                ramp_step = state["step"] - args.branch_from_step
            elif state["stage"] > 1:
                ramp_step = state["stage_step"]
            if ramp_step is not None and 0 <= ramp_step < args.ramp_steps:
                frac = ramp_step / args.ramp_steps
                lr = args.lr * (args.ramp_start + (1.0 - args.ramp_start) * frac)
        return lr

    def ensure_full_data():
        nonlocal bootstrap, train_seqs, group_ids, micro_steps_per_pass
        if not bootstrap:
            return
        from hashlib import sha256
        from pathlib import Path
        deadline = time.monotonic() + 16200
        gate = Path(args.bootstrap_ready)
        while not gate.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Final data freeze did not become ready: {gate}")
            time.sleep(10)
        receipt = json.loads(gate.read_text())
        digest = sha256((Path(args.data_dir) / "manifest.json").read_bytes()).hexdigest()
        if digest != receipt["manifest_sha256"]:
            raise RuntimeError("Final data manifest differs from the verified freeze")
        full = TokenSequences(args.data_dir, "train", args.context)
        original = train_seqs.manifest["train"]["files"]
        if full.manifest["train"]["files"][:len(original)] != original:
            raise RuntimeError("Bootstrap training shards are not the exact prefix of the frozen corpus")
        if full.manifest["heldout"]["files"] != held_seqs.manifest["heldout"]["files"]:
            raise RuntimeError("Bootstrap and final held-out inputs differ")
        train_seqs = full
        group_ids = torch.as_tensor(np.load(os.path.join(args.data_dir, "target_groups.npy")), device=device)
        micro_steps_per_pass = len(train_seqs) // (world * args.micro_batch)
        bootstrap = False
        record("data_ready", {"train/data_sequences": len(train_seqs), "manifest_sha256": digest})
        if main_proc:
            print(f"Verified complete corpus and exact ordered prefix at update {state['step']}", flush=True)

    @torch.no_grad()
    def heldout_loss():
        """Mean next-token loss over the held-out set, in nats per token."""
        nonlocal sae_masks
        ensure_full_data()
        if args.heldout_sae_labels and sae_masks is None:
            ready = torch.tensor(main_proc and os.path.isfile(args.heldout_sae_labels), device=device)
            if ddp:
                dist.broadcast(ready, src=0)
            if ready.item():
                masks = load_sae_masks(args.heldout_sae_labels, args.data_dir, (len(held_seqs), args.context))
                sae_masks = torch.as_tensor(masks, device=device)
        model.eval()
        eval_groups = group_names + (SAE_GROUPS if sae_masks is not None else ())
        totals = torch.zeros((2, len(eval_groups) + 1), dtype=torch.float64, device=device)
        mine = list(range(rank, len(held_seqs), world))
        for i in range(0, len(mine), args.micro_batch):
            indices = mine[i:i + args.micro_batch]
            seq = held_seqs.get(indices).to(device)
            target = seq[:, 1:].reshape(-1)
            with autocast():
                logits = model(seq[:, :-1], state["loops"])
                losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                         target, reduction="none")
            totals[0, 0] += losses.double().sum()
            totals[1, 0] += target.numel()
            if group_ids is not None:
                groups = group_ids[target]
                for g in range(len(group_names)):
                    match = groups == g
                    totals[0, g + 1] += torch.where(match, losses, 0.).double().sum()
                    totals[1, g + 1] += match.sum()
            if sae_masks is not None:
                bits = sae_masks[indices].reshape(-1)
                for g, _ in enumerate(SAE_GROUPS):
                    match = (bits & (1 << g)) != 0
                    column = len(group_names) + 1 + g
                    totals[0, column] += torch.where(match, losses, 0.).double().sum()
                    totals[1, column] += match.sum()
        if ddp:
            dist.all_reduce(totals)
        model.train()
        eval_tail.clear()
        loss_sum, counts = totals.cpu().tolist()
        for g, name in enumerate(eval_groups, start=1):
            if counts[g] > 0:
                eval_tail[f"eval/{name}_loss"] = loss_sum[g] / counts[g]
                eval_tail[f"eval/{name}_tokens"] = int(counts[g])
        eval_tail["eval/tokens"] = int(counts[0])
        assert counts[0] == len(held_seqs) * args.context
        return loss_sum[0] / counts[0]

    # ---- training ----
    model.train()
    if main_proc:
        print(f"start: step {state['step']}, R = {state['loops']}, grow = {not args.no_grow}")
    record("session", {"start_step": launch_step, "wall_time": state.get("wall_time", 0.0)})
    launch_clock = time.monotonic()
    carried_wall = state.get("wall_time", 0.0)
    if args.eval_on_start and launch_step == args.branch_from_step:
        baseline = heldout_loss()
        record("eval", {"eval/loss": baseline, **eval_tail})
    if state["step"] == 0:
        measure_svd()                           # the starting point, before any training
    t_last, steps_since_log, loss_since_log = time.time(), 0, 0.0

    while state["finished"] is None:
        if bootstrap:
            next_end = state["micro_step"] * world * args.micro_batch + args.batch_size
            if os.path.isfile(args.bootstrap_ready) or next_end > len(train_seqs):
                ensure_full_data()
        lr = learning_rate()
        for g in opt.param_groups:
            g["lr"] = lr

        step_loss = torch.zeros((), device=device)
        local_targets = 0
        for micro in range(accum):
            seq = train_batch(train_seqs, state["micro_step"], rank, world, args.micro_batch)
            seq = seq.to(device, non_blocking=True)
            sync = net.no_sync() if ddp and micro + 1 < accum else contextlib.nullcontext()
            with sync:
                with autocast():
                    loss_sum, n = net(seq[:, :-1], state["loops"], targets=seq[:, 1:])
                loss = loss_sum / n
                (loss / accum).backward()
            local_targets += n
            step_loss += loss.detach() / accum
            state["micro_step"] += 1
            if main_proc and not bootstrap and state["micro_step"] % micro_steps_per_pass == 0:
                print(f"note: the training text has been read "
                      f"{state['micro_step'] // micro_steps_per_pass} time(s); it now repeats", flush=True)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        finite_and_count = torch.stack((step_loss, grad_norm.float(), torch.tensor(float(local_targets), device=device)))
        if ddp:
            dist.all_reduce(finite_and_count)
        global_loss, global_grad, targets_this_update = finite_and_count.tolist()
        if not math.isfinite(global_loss) or not math.isfinite(global_grad):
            raise FloatingPointError(f"Nonfinite loss or gradient before update {state['step'] + 1}")
        assert targets_this_update == tokens_per_step, targets_this_update
        opt.step()
        opt.zero_grad(set_to_none=True)
        state["step"] += 1
        state["stage_step"] += 1
        steps_since_log += 1
        loss_since_log += global_loss / world
        state["wall_time"] = carried_wall + time.monotonic() - launch_clock

        if state["step"] % args.log_every == 0 or state["step"] == launch_step + 1:
            now = time.time()
            tps = tokens_per_step * steps_since_log / (now - t_last)
            record("train", {"train/loss": loss_since_log / steps_since_log,
                             "train/grad_norm": float(grad_norm), "train/lr": lr,
                             "train/tokens_per_sec": tps, "train/loops": state["loops"],
                             "train/target_tokens_per_update": int(targets_this_update),
                             "elapsed_seconds": state["wall_time"],
                             "train/max_allocated_bytes_rank0": torch.cuda.max_memory_allocated(device) if use_cuda else 0})
            if main_proc and state["step"] % (args.log_every * 10) == 0:
                print(f"step {state['step']:>8}  R {state['loops']:>2}  "
                      f"loss {loss_since_log / steps_since_log:.4f}  "
                      f"lr {lr:.2e}  {tps/1e3:.0f}k tok/s", flush=True)
            t_last, steps_since_log, loss_since_log = now, 0, 0.0

        # ---- held-out loss and the growth rule ----
        if state["stage_step"] % args.eval_every == 0:
            v = heldout_loss()
            t = state["stage_step"]
            state["history"][t] = v
            assert math.isfinite(v), v
            record("eval", {"eval/loss": v, **eval_tail,
                            "elapsed_seconds": carried_wall + time.monotonic() - launch_clock})
            measure_svd()
            if main_proc:
                print(f"step {state['step']:>8}  R {state['loops']:>2}  held-out loss {v:.4f}", flush=True)

            earlier = state["history"].get(t - args.window)
            plateau = (not args.no_grow and t >= args.min_stage_steps
                       and earlier is not None and earlier - v < args.margin)
            if plateau:
                R = state["loops"]
                state["plateaus"][R] = v
                record("plateau", {"plateau/loss": v, "plateau/loops": R,
                                   "plateau/stage_steps": t})
                save(f"plateau_R{R}.pt")
                previous = state["plateaus"].get(R - 1)
                if previous is not None and previous - v < args.margin:
                    state["finished"] = f"loop {R} did not lower the level by {args.margin}"
                elif R >= args.max_loops:
                    state["finished"] = f"reached the limit of {args.max_loops} loops"
                else:
                    state["loops"] = R + 1
                    state["stage"] += 1
                    state["stage_step"] = 0
                    state["history"] = {}
                    after = heldout_loss()      # right after the loop is added; not the test
                    record("loop_added", {"eval/loss_after_add": after,
                                          **{k.replace("eval/", "eval_after_add/"): v for k, v in eval_tail.items()}})
                    measure_svd()               # with the new loop, before it has trained
                    if main_proc:
                        print(f"==> L*({R}) = {v:.4f}. Loop added: R = {R + 1}. "
                              f"Held-out loss right after: {after:.4f}", flush=True)
            t_last = time.time()

        state["wall_time"] = carried_wall + time.monotonic() - launch_clock
        if args.target_step and state["step"] >= args.target_step:
            state["finished"] = "target update reached"
        if args.ckpt_every > 0 and state["step"] % args.ckpt_every == 0:
            save_rolling()
        if args.max_steps and state["step"] - launch_step >= args.max_steps:
            state["finished"] = f"max_steps {args.max_steps} reached"

    # ---- end ----
    final = heldout_loss()
    record("end", {"eval/loss": final, **eval_tail, "elapsed_seconds": state.get("wall_time", 0.0)})
    save("final.pt")
    if main_proc:
        print(f"finished: {state['finished']}")
        print(f"final held-out loss: {final:.4f}")
        for R in sorted(state["plateaus"]):
            print(f"  L*({R}) = {state['plateaus'][R]:.4f}")
        log_file.close()
    if main_proc:
        token_writer.close()
        update_writer.close()
    if ddp:
        dist.destroy_process_group()

# =============================================================================
if __name__ == "__main__":
    import sys
    train_main(sys.argv[1:])
