from matrix import *
def test_delivery():
    spec=read(Path(__file__).parent/'recipes/n2.json')
    choices={c['label']:c for _,c in jobs(spec,True)}
    assert len(choices)==80
    for l in ('lex_aux','lex_sharp','std_wide','std_sq','q_scale','q_add','q_fscale','gated','all_scale','width128'):
        c=choices[l]
        m,opt=make_model(c)
        mapping={id(p):g['scale'] for g in opt.param_groups for p in g['params']}
        assert len(mapping)==len(list(m.parameters()))
        for k,p in m.named_parameters():
            role='decoder_qk' if k.startswith(('dec_attn.q_proj.', 'dec_attn.k_proj.')) else 'decoder_vo' if k.startswith(('dec_attn.o_proj.', 'dec_attn.v_proj.')) else 'rest'
            want=c.get('decoder_rates',{}).get(role,1)
            assert mapping[id(p)]==want
        x=torch.randint(m.vocab,(3,33),device='cuda')
        z=m(x,trace=True)
        x2=x.clone();x2[:,16:]=x[:,16:].roll(1,0)
        z2=m(x2,trace=True)
        torch.testing.assert_close(z2['logits'][:,:16],z['logits'][:,:16],rtol=0,atol=0)
        if l.startswith('q_'):
            from pyramid import _rms_norm_no_param as norm
            b=norm(z['fine']);a=norm(z['fine'] if l.endswith('fscale') else z['coarse'])
            p=b+.5*a if l.endswith('add') else b*(1+.5*a.tanh())
            torch.testing.assert_close(m.dec_attn.q_proj(m.dec_attn_norm(p)),z['q'])
        z['logits'].square().mean().backward()
        assert all(p.grad is not None for p in m.parameters())
        print(l,'passed')
if __name__=='__main__':test_delivery()

