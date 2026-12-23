"""Launch the paired runner with matching FlexAttention input dtypes."""


def install(source):
    compiled = source._flex_attn_compiled

    def flex_with_matching_dtypes(q, k, v, *args, **kwargs):
        return compiled(q.to(v.dtype), k.to(v.dtype), v, *args, **kwargs)

    source._flex_attn_compiled = flex_with_matching_dtypes


if __name__ == '__main__':
    import runner
    import train_d3_v6_ceiling as source

    install(source)
    runner.MILESTONES.update([250, 500, 1000, 3000, 6000])
    runner.main()
