"""Use 1216 checks, manifests and TensorBoard helpers for transparent handoff."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=Path('/data/250010109/Research_System')
CODEBASE=REPO/'Projects/small-model-moe/code'
if not (HERE/'util.py').exists():
    sys.path.extend(str(CODEBASE/p) for p in ('1216_causal_experts','1215_attention_update_allocation'))
os.environ['CE_HOME']=os.environ.get('UM_HOME','/data/250010109/MoE_Router/experiments/1217_unet_moe')
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION','python')
from util import sha,save,file_digests,check_files,seal,np,json,ROOT,time,hashlib,shutil
def read(p):return json.loads(Path(p).read_text())
def registry_id(rel):return 'um1217_'+str(rel).replace('/','_')
def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes(order='C'))
    return h.hexdigest()
