"""A bounded CPU one-hop and two-hop error audit on calibration prefixes only."""
import argparse
import csv
from qwen_common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=17);p.add_argument('--step',type=int,required=True);p.add_argument('--per-combo',type=int,default=4)
 a=p.parse_args();torch.set_num_threads(4)
 folder=OUT/f'course_{a.seed}';ck=folder/f'course_step_{a.step}.pt';m=LookupModel.from_checkpoint(ck,device='cpu')
 classes=candidates(panel('train'));rows=[]
 for variant in ('orig','key_edit'):
  ds=panel('calibration',variant);idx=balanced(ds,a.per_combo)
  for off in range(0,len(idx),8):
   ia=idx[off:off+8];r=take(ds,ia);ids=[];ps=[]
   for j,l in enumerate(r['lengths']):
    v=r['input_ids'][j,:l].tolist();q=len(v)-1;v+=TOK.encode('\nThe intermediate entity is',add_special_tokens=False).ids;b=len(v)-1;v+=[int(r['u_ids'][j])]+TOK.encode('. Its requested property is',add_special_tokens=False).ids
    ids.append(v);ps.append([q,b,len(v)-1])
   seq=torch.tensor([x+[0]*(max(map(len,ids))-len(x)) for x in ids]);pos=torch.tensor(ps)
   with torch.inference_mode():h=m.forward_features(seq,pos)[0];log=logits(m,h)
   for j in range(len(ia)):
    opts=torch.tensor(r['choices'][j],dtype=torch.long);u=torch.tensor(r['u_choices'][j],dtype=torch.long);gold=int(r['answer_ids'][j])
    y=int(opts[log[j,0,opts].argmax()]);pred_u=int(u[log[j,1,u].argmax()]);given=int(opts[log[j,2,opts].argmax()])
    rows.append(dict(family=int(r['family_id'][j]),frequency=int(r['frequency'][j]),row_id=int(r['row_id'][j]),variant=variant,direct=y==gold,first=pred_u==r['u_ids'][j],given_u=given==gold))
 for freq in (16,8,3,1):
  cut=[x for x in rows if x['frequency']==freq and x['variant']=='orig'];print(freq,len(cut),*[round(float(np.mean([x[f] for x in cut])),3) for f in ('direct','first','given_u')])
 out=folder/f'diagnostic_cal_cpu_{a.step}.csv'
 with out.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
