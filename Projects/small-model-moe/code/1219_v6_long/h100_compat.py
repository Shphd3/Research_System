"""Adapt FlexAttention input dtypes and dual-value backward tiling on H100."""


def install(source):
    compiled = source._flex_attn_compiled

    def flex_on_h100(q, k, v, *args, **kwargs):
        if v.shape[-1] == 256:
            kwargs['kernel_options'] = {
                'bwd_BLOCK_M1': 32,
                'bwd_BLOCK_N1': 32,
                'bwd_BLOCK_M2': 32,
                'bwd_BLOCK_N2': 32,
                'bwd_num_stages': 2,
            }
        return compiled(q.to(v.dtype), k.to(v.dtype), v, *args, **kwargs)

    source._flex_attn_compiled = flex_on_h100
