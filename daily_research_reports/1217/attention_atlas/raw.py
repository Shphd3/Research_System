if 'n2' not in nat:
 run='n2';d={};base=E/'remote/n2';cfg=js(base/'release/n2.json')
 for i,mod in enumerate(cfg['models']):
  k=mod['label'];opts=cfg['base']|mod;configs[run,k]=opts
  r=[js(base/f'results/train/{s}_base_{i:02d}_{k}/metrics.json')for s in cfg['worlds']]
  assert all(a['evals'][-1]['step']==2048 and a['evals'][-1]['tokens']==16777216 and a['final'] for a in r)
  z=[a['evals'][-1]['tail'] for a in r];v={}
  for b in ('all','tail_first','tail_seen','tail','first'):
   t='' if b=='all' else b+'_';vals=[a[t+'nll']for a in z]
   v[b]=avg(vals);v['n_'+b]=z[0][t+'n'];v['s_'+b]=json.dumps(vals)
   assert v['n_'+b]==z[1][t+'n']==nat['n1']['std_aux']['n_'+b]
  d[k]=v
  nraw.append(dict(run=run,model=k,params=r[0]['info']['params'],seconds=avg(a['seconds'] for a in r),**v,arch=json.dumps(opts)))
 nat[run]=d

