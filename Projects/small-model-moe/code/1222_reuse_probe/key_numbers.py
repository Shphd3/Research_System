from brief import *
s=15259
def span(r):
 return [round(float(r[k]),6)for k in ('delta','lo','hi')]
if (L/f'p0_{s}.csv').exists():
 for g in [0,1,2,3,4,5]:
  z=point(s,g)
  print(g,z['targets'],val(z,'base'),val(z,'reuse'),span(z),t(point(s,g,'mass')),t(point(s,g,'within')))
 for m in ['nll','mass','within','within_rank','within_top1','within_top5']:
  print(m,span(point(s,k=m)),'block8',span(point(s,k=m,block=8)))
 for g in [0,3,5]:
  print('seen',g,span(point(s,g,panel='seen')))
 for name in ['B_on-B_off','R_off-R_on','B_oldF','R_oldF']:
  print(name,span(fx(s,name,5,'p2_effects')),span(fx(s,name,3,'p2_effects')))
 for j in [3,6,9]:
  print(j,[(round(float(rd(s,k,j)['base']),3),round(float(rd(s,k,j)['reuse']),3)) for k in ['gate','direct_write','fused_write','direct_read_cos','fused_read_cos']])
if (L/f'p2_cross_{s}.csv').exists():
 for name in ['R_on-B_off','B_on-B_off','R_off-R_on','R_off-B_off','R_on-B_on','train_x_rule']:
  print(name,span(fx(s,name,5)),span(fx(s,name,3)))
 for name in ['Reuse-Base','offset-Base','Reuse-offset']:print(name,span(off(s,name)))
if (L/f'p1_blocks_{s}.csv').exists():
 for site in ['residual','attention']:
  print(site,bars(s,'held_top8',site))
  for arm in ['base','reuse']:
   print(arm,*(round(avg(s,arm,site,k),5)for k in ['center_top8','center_erank','held_top8','in_b0','in_b3','out_b0','out_b3']))
if (L/f'p3_step_{s}.csv').exists():
 for r in [cos(s),cos(s,'shared_expert'),direct(s,'delta_H'),direct(s,'delta_T'),direct(s,'delta_Tmass'),direct(s,'delta_Tin'),direct(s,'delta_T','equalH')]:
  print(r['metric'],t(r,'base'),t(r,'reuse'),span(r))
