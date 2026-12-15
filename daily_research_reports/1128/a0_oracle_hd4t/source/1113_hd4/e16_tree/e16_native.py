"""E16 forward: BF16 Qwen3 hidden activations, FP32 SAE projection and TopK."""
import torch

from hd4_teacher import MLPInputCaptured, LAYER
from hd4_teacher import load_teacher as load_base_teacher


def load_teacher(device="cuda"):
    with torch.random.fork_rng(devices=[]):
        model, sae = load_base_teacher(device)
    if sae.encoder.weight.dtype != torch.float32:
        raise ValueError("Expected FP32 E16 encoder weights")
    return model, sae


@torch.inference_mode()
def encode(model, sae, input_ids, bf16=True):
    if not bf16:
        raise ValueError("E16 teacher model must run BF16")
    def capture(_module, args):
        raise MLPInputCaptured(args[0])
    hook = model.layers[LAYER].mlp.register_forward_pre_hook(capture)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(input_ids=input_ids, use_cache=False)
    except MLPInputCaptured as result:
        rows = result.activation.reshape(-1, sae.d_model)
    else:
        raise RuntimeError("Qwen3 did not reach E16 pre-MLP hook")
    finally:
        hook.remove()
    indices, values = [], []
    with torch.autocast("cuda", enabled=False):
        for chunk in rows.split(1024):
            projection = sae.encoder(chunk.float())
            if projection.dtype != torch.float32:
                raise RuntimeError("E16 projection lost FP32")
            value, index = torch.topk(projection.relu_(), sae.k, dim=-1, sorted=False)
            indices.append(index)
            values.append(value)
    return torch.cat(indices), torch.cat(values)
