"""Post hoc descriptive ratios: aggregate harm to T per unit improvement of H."""
from recheck import *
def calc(s):
 both=[read(O/f'{a}{s}_by_module.csv')for a in ['base','reuse']]
 r=[]
 for group in ['all','shared','other']:
  vals=[]
  for rows in both:
   a=np.array([[-float(q[group+'_H']),float(q[group+'_T'])]for q in rows])
   z=np.vstack((a.sum(0),boot(len(a))@a))
   if (z[:,0]<=0).any():break
   vals.append(z[:,1]/z[:,0])
  if len(vals)!=2:
   print(s,group,'excluded as denominator may vanish');continue
  st=dict(step=s,subset=group)
  for k,x in [('base',vals[0]),('reuse',vals[1]),('delta',vals[1]-vals[0])]:
   st[k]=x[0]
   prefix=k+'_' if k!='delta' else ''
   st[prefix+'lo'],st[prefix+'hi']=np.quantile(x[1:],[.025,.975])
  r.append(st)
  print(s,group,*(round(st[k],5)for k in ['base','reuse','delta','lo','hi']))
 save(f'p3_ratio_{s}.csv',r)
if __name__=='__main__':
 for n in sys.argv[1:]:calc(int(n))
