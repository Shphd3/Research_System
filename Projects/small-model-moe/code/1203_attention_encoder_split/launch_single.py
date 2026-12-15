"""Run exactly one frozen four-way E06 paper-panel lane in a one-GPU ACP pod."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

SOURCE = Path("/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/source")
sys.path.insert(0, str(SOURCE))
import launch_workers as panel


def inspect_device(slot):
    import torch
    if torch.cuda.device_count()!=1:
        raise RuntimeError(f"Expected one visible GPU, found {torch.cuda.device_count()}")
    prop=torch.cuda.get_device_properties(0)
    if "H100" not in prop.name or prop.total_memory < 75*2**30:
        raise RuntimeError(f"Unexpected single GPU {prop}")
    buf=ctypes.create_string_buffer(32)
    if ctypes.CDLL("libcudart.so.12").cudaDeviceGetPCIBusId(buf,len(buf),0):
        raise RuntimeError("CUDA PCI lookup failed")
    bus=buf.value.decode()
    out=subprocess.check_output(["nvidia-smi","-i",bus,"--query-gpu=uuid,name,memory.total","--format=csv,noheader,nounits"],text=True)
    uid,name,mem=[v.strip() for v in out.strip().split(",")]
    eye=torch.eye(4,device="cuda")
    assert uid.startswith("GPU-") and (eye@eye).sum().item()==4
    row=dict(slot=slot,pci_bus=bus,uuid=uid,name=name,memory_MiB=int(mem),
             torch=torch.__version__,cuda=torch.version.cuda,python=sys.version,host=socket.gethostname(),utc=panel.utc())
    dest=panel.RECEIPTS/"single"/f"hardware_slot{slot}.json"
    panel.atomic(dest,row)
    print(json.dumps(row),flush=True)


def run(slot):
    plan=json.loads(panel.PLAN.read_text())
    for name,digest in plan["source_sha256"].items():
        if panel.sha(SOURCE/name)!=digest:
            raise RuntimeError(f"Frozen source changed: {name}")
    expected=json.loads((panel.RECEIPTS/"single"/"launcher_sha256.json").read_text())
    if panel.sha(__file__)!=expected["launch_single_sha256"]:
        raise RuntimeError("Single worker source changed")
    data=json.loads((panel.RECEIPTS/"paired_data_preflight.json").read_text())
    for spec in data["rows"].values():
        if panel.sha(spec["path"])!=spec["sha256"]:
            raise RuntimeError("Remote source binary hash mismatch")
    subprocess.run([sys.executable,__file__,str(slot),"--hardware"],check=True)
    gpu=json.loads((panel.RECEIPTS/"single"/f"hardware_slot{slot}.json").read_text())
    panel.run_lane(slot,plan,{slot:gpu})
    panel.atomic(panel.RECEIPTS/"single"/f"complete_slot{slot}.json",
                 dict(slot=slot,utc=panel.utc(),state="SUCCEEDED",models=sum(t["slot"]==slot for t in plan["runs"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("slot",choices=range(4),type=int)
    p.add_argument("--hardware",action="store_true");a=p.parse_args()
    (inspect_device if a.hardware else run)(a.slot)
