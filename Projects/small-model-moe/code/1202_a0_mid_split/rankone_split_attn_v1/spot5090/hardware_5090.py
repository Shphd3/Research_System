"""Check the production four-GPU assignment, shared mount and NCCL before training."""
import argparse
import ctypes
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import os
import socket
import subprocess
import sys

import torch
import torch.distributed as dist


def atomic_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def hardware_check(output):
    rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 4 or torch.cuda.device_count() != 4:
        raise RuntimeError("The training job requires four CUDA devices in one node")
    torch.cuda.set_device(rank)
    props = torch.cuda.get_device_properties(rank)
    if '5090' not in props.name or props.total_memory < 30 * 2**30 or (props.major, props.minor) != (12, 0) or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f'Unexpected CUDA device at local rank {rank}: {props}')
    # PCI resolution follows CUDA's device order, including CUDA_VISIBLE_DEVICES reordering.
    bus = ctypes.create_string_buffer(32)
    runtime = ctypes.CDLL('libcudart.so.12')
    if runtime.cudaDeviceGetPCIBusId(bus, len(bus), rank) != 0:
        raise RuntimeError('Unable to resolve the physical PCI device')
    query = subprocess.check_output(['nvidia-smi', '-i', bus.value.decode(),
             '--query-gpu=uuid,name,memory.total', '--format=csv,noheader,nounits'], text=True)
    uuid, gpu_name, memory_mib = [part.strip() for part in query.strip().split(',')]
    if not uuid.startswith('GPU-'):
        raise RuntimeError('A physical GPU UUID was required')
    dist.init_process_group('nccl', timeout=timedelta(seconds=120))
    try:
        probe = torch.tensor([float(rank + 1)], device=f'cuda:{rank}')
        dist.all_reduce(probe)
        if probe.item() != 10:
            raise RuntimeError('NCCL all-reduce over four local ranks failed')
        evidence = {'rank': rank, 'device_uuid': uuid, 'device_name': gpu_name,
                    'nvidia_smi_memory_mib': int(memory_mib) if memory_mib.isdigit() else None,
                    'torch_device_memory_bytes': props.total_memory,
                    'host': socket.gethostname(), 'pci_bus': bus.value.decode(), 'nccl_sum': probe.item()}
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / f'hardware_rank_{rank}.json', evidence)
        gathered = [None] * 4
        dist.all_gather_object(gathered, evidence)
        if len({r['device_uuid'] for r in gathered}) != 4 or len({r['host'] for r in gathered}) != 1:
            raise RuntimeError('Unexpected distributed topology')
        if rank == 0:
            for r in gathered:
                if json.loads((output / f"hardware_rank_{r['rank']}.json").read_text()) != r:
                    raise RuntimeError('Shared filesystem round-trip mismatch')
            payload = {'verified_at': datetime.now(timezone.utc).isoformat(), 'status': 'PASS',
                       'devices': gathered, 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
                       'python': sys.version, 'resource_profile': os.environ.get('RESOURCE_PROFILE'),
                       'image_url':os.environ.get('IMAGE_URL')}
            atomic_json(output / 'remote_hardware.json', payload)
            print(json.dumps(payload), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    hardware_check(parser.parse_args().output)
