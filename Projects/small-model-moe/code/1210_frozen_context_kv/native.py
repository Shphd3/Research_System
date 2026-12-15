"""Read native Qwen3 tensors and replay a frozen attention layer."""

from contextlib import ExitStack
import importlib.util

import torch


def load_model(path):
    # This container has optional audio/image builds for a different Torch ABI.
    find_spec = importlib.util.find_spec
    try:
        importlib.util.find_spec = lambda name, *args, **kwargs: (
            None if name.split('.')[0] in {'torchvision', 'torchaudio', 'librosa'}
            else find_spec(name, *args, **kwargs)
        )
        from transformers.models.qwen3 import modeling_qwen3
    finally:
        importlib.util.find_spec = find_spec
    model = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval().requires_grad_(False)
    return model, modeling_qwen3


def with_rope(keys, cos, sin):
    a, b = keys.chunk(2, dim=-1)
    return keys * cos[:, None] + torch.cat((-b, a), dim=-1) * sin[:, None]


def expand_groups(x, query_heads):
    return x.repeat_interleave(query_heads // x.shape[1], dim=1)


class NativeForward:
    def __init__(self, model, implementation, *, capture_hidden=False, capture_qkv=True):
        self.model = model.model
        self.interface = implementation.ALL_ATTENTION_FUNCTIONS
        self.capture_hidden = capture_hidden
        self.capture_qkv = capture_qkv
        self.patch = None
        self.stack = ExitStack()

    def __enter__(self):
        self.native = self.interface['sdpa']
        self.interface['sdpa'] = self.attention
        self.stack.callback(self.interface.__setitem__, 'sdpa', self.native)

        def save_rope(_module, _args, out):
            self.rope = out

        self.stack.callback(self.model.rotary_emb.register_forward_hook(save_rope).remove)
        if self.capture_hidden:
            modules = [self.model.embed_tokens, *self.model.layers]
            for i, layer in enumerate(modules):
                def save_hidden(_module, _args, out, index=i):
                    if self.capture_hidden:
                        self.hidden[index] = out[0] if isinstance(out, tuple) else out

                self.stack.callback(layer.register_forward_hook(save_hidden).remove)
        for i, layer in enumerate(self.model.layers):
            def save_pre_key(_module, _args, out, index=i):
                if self.capture_qkv or (self.patch and self.patch[0] == index):
                    self.pre_keys[index] = out.transpose(1, 2)

            self.stack.callback(layer.self_attn.k_norm.register_forward_hook(save_pre_key).remove)
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def attention(self, module, q, k, v, mask, **kwargs):
        layer = module.layer_idx
        if self.capture_qkv:
            self.qkv[layer] = q, k, v
        if self.patch and self.patch[0] == layer:
            if mask is not None or q.shape[-2] != k.shape[-2]:
                raise ValueError('The pooling intervention expects unpadded full causal sequences')
            _, size, mode = self.patch
            positions = torch.arange(q.shape[-2], device=q.device)
            out, _ = pooled_attention(q, k, v, self.pre_keys[layer], self.rope,
                                      positions, size, mode, kwargs['scaling'])
            return out.transpose(1, 2).contiguous().to(q.dtype), None
        return self.native(module, q, k, v, mask, **kwargs)

    def forward(self, ids):
        self.hidden = {}
        self.qkv = {}
        self.pre_keys = {}
        return self.model(input_ids=ids, use_cache=False).last_hidden_state


def logits(q, k, scale):
    k = expand_groups(k, q.shape[1])
    return (q.float() @ k.float().transpose(-1, -2)) * scale


def repeated_block_mean(x, size):
    if x.shape[-2] % size:
        raise ValueError('Sequence length must be a multiple of block size')
    return x.unflatten(-2, (-1, size)).float().mean(dim=-2).repeat_interleave(size, dim=-2)


def pooled_attention(q, k, v, pre_key, rope, positions, size, mode, scale):
    """Keep the original positions and logits multiplicities for each shared slot."""
    columns = torch.arange(k.shape[-2], device=q.device)
    eligible = (columns >= 8) & (columns // size * size + size - 1 <= positions[:, None] - 16)
    visible = columns <= positions[:, None]
    q = q.index_select(-2, positions)
    scores = logits(q, k, scale)
    if size > 1 and 'K' in mode:
        pooled_k = with_rope(repeated_block_mean(pre_key, size), *rope)
        scores = torch.where(eligible, logits(q, pooled_k, scale), scores)
    p = scores.masked_fill(~visible, -torch.inf).softmax(dim=-1)
    values = expand_groups(v.float(), q.shape[1])
    out = p @ values
    if size > 1 and 'V' in mode:
        delta = repeated_block_mean(values, size) - values
        out = out + (p * eligible) @ delta
    return out, p
