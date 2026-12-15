#!/usr/bin/env python3
"""Compare micro batches with a fixed per-device effective batch of 32 sequences."""
import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ.get('RANKONE_PROJECT_DIR',str(Path(__file__).resolve().parents[1])))
import torch
import torch.nn.functional as F
from data import BinaryTokenCorpus
from model import Qwen3Config, Qwen3LM
from rankone import GeometryAdamW, convert_rankone
from train import ordinary_optimizer, prepare_rank_shapes, resolve_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--mode', choices=['baseline', 'rankone'], required=True)
    p.add_argument('--micro', type=int, required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--effective-batch', type=int, default=32)
    args = p.parse_args()
    assert args.effective_batch % args.micro == 0
    torch.cuda.set_device(0)
    torch.manual_seed(7)
    cfg = resolve_config(Path(args.config))
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = Qwen3LM(Qwen3Config(**cfg['model'])).cuda()
    if args.mode == 'rankone':
        convert_rankone(model)
        prepare_rank_shapes(model, payload['rankone_ranks'])
        for module in model.modules():
            if hasattr(module, 'forward_mode'):
                module.forward_mode = 'materialized'
                module.expert_mutual_orthogonality = bool(
                    cfg['rankone'].get('expert_mutual_orthogonality', True)
                )
    model.load_state_dict(payload['model'])
    if args.mode == 'baseline':
        optimizer = ordinary_optimizer(model, cfg['optimizer'])
    else:
        o = cfg['optimizer']
        optimizer = GeometryAdamW(model, o['lr'], (o['beta1'], o['beta2']),
                                  o['eps'], o['weight_decay'], 'grouped')
    if payload.get('optimizer') is not None:
        optimizer.load_state_dict(payload['optimizer'])
    corpus = BinaryTokenCorpus(cfg['data']['manifest'], cfg['model']['max_seq_len'], cfg['model']['vocab_size'])
    accumulation = args.effective_batch // args.micro
    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(4 + args.steps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for m in range(accumulation):
            x, y = corpus.batch('train', step, m, 0, args.micro, 1, accumulation, torch.device('cuda'))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / accumulation
            loss.backward()
            del logits, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 4:
            elapsed.append(time.perf_counter() - start)
    result = dict(mode=args.mode, micro=args.micro, accumulation=accumulation,
                  median_seconds=statistics.median(elapsed), seconds=elapsed,
                  effective_batch=args.effective_batch,
                  tokens_per_second=args.effective_batch*cfg['model']['max_seq_len']/statistics.median(elapsed),
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    Path(args.output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
