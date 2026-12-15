import json,math
from functools import lru_cache
import numpy as np
import pandas as pd
from data import *
from choose import recover,ordered
from scipy.special import expit
def frame(name):return pd.read_csv(OUT/(name+'.csv'))
def write(name,rows):pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
def boots(x,f):
    a=pd.DataFrame({'x':x,'f':f}).dropna()
    if not len(a):return [np.nan,np.nan,np.nan,0,0]
    agg=a.groupby('f')['x'].agg(['sum','count']).to_numpy()
    if len(agg)==1:return [a.x.mean(),np.nan,np.nan,len(a),1]
    rng=np.random.default_rng(11303);ix=rng.integers(len(agg),size=(1000,len(agg)))
    sample=agg[ix].sum(axis=1);lo,hi=np.quantile(sample[:,0]/sample[:,1],[.025,.975])
    return [a.x.mean(),lo,hi,len(a),len(agg)]
def auditall(panels):
    toks=encode_all(); rows=[]; checks=[]
    for src in ('proof','natural'):
        for r in panels[src]:
            check=audit(r,toks)
            if not check or check!=r['audit']:raise AssertionError(r['id'])
            if src=='proof':
                if r['oracle']!=[[r['gold']==0,r['gold']==1],[r['gold']==1,r['gold']==0],[r['gold']==0,r['gold']==1]]:raise AssertionError()
            elif not(r['oracle'][0]==r['oracle'][2]!=r['oracle'][1]):raise AssertionError()
            if src=='natural':
                for d in check.values():
                    reserved={stem(x) for x in WORDS.findall(' '.join(r['options'])+' '+d['last_ten'])}
                    assert not reserved.intersection(stem(x) for w in r['source_words'] for x in WORDS.findall(w))
            rows.append(dict(id=r['id'],family=r['family'],corpus=src,edited_words=r['words'],candidate_text=r['options'],source_words=r.get('source_words'),gold=r['oracle'],tokenizers=check))
            for m,d in check.items():
                checks.append(dict(id=r['id'],corpus=src,model=m,edit_distance=d['distance'][0],control_distance=d['distance'][1],gap=d['gap'],width=d['width'],overlap=len(d['overlap'])))
    old=[]
    import string
    for r in panels['history']:
        if r['group']!='wrong':continue
        start,end,new=r['premise']['edit'];prev=r['orig'][start:end]
        tails=[WORDS.findall(o.lower())[-1] for o in r['options']]
        old.append(dict(id=r['id'],old=prev,new=new,tails=tails,overlap={prev.lower(),new.lower()}==set(tails)))
    count=sum(x['overlap'] for x in old)
    (OUT/'lexical_audit.json').write_text(json.dumps(dict(stemmer='English Snowball 3.0.1; edited token and whole natural field',checked=len(rows),passed=len(rows),rule='Both tokenizers, aligned contiguous equal width, gap <= 2, distance >= 40, no changed stems in answers or final ten token text, one-token decisions.',historical_lexical=count,historical=old,items=rows),ensure_ascii=False,indent=1))
    write('lexical_distances',checks)
def run():
    panels={src:content(OLD/'proofwriter_verified.jsonl' if src=='history' else OUT/(src+'_panel.jsonl')) for src in ('proof','history','natural')}
    auditall(panels)
    cr=[];metrics=[];tr=[];patches=[];heads=[];assign=[];joint=[]
    def add(metric,x,f,m,src,g,**etc):
        est,lo,hi,n,k=boots(x,f)
        metrics.append(dict(model=m,corpus=src,group=g,metric=metric,estimate=est,ci_low=lo,ci_high=hi,n=n,families=k,**etc))
    for m in BASE:
        fixed=[r for r in content(OLD/'head_assignments.jsonl') if r['model']==m][0]['full_rank_heads']
        orig_scores={r['id']:r for r in content(OLD/f'joint_{m}.jsonl')}
        for src,cases in panels.items():
            traces={r['id']:r for r in content(OUT/f'{src}_{m}_trace.jsonl')} if src!='natural' else {}
            follows={r['id']:r for r in content(OUT/f'{src}_{m}_follow.jsonl')}
            expected={r['id'] for r in cases if src!='history' or r['group']=='wrong'}
            assert expected==set(follows)
            if src=='proof':
                finalheads=ordered(list(traces.values()));a=set(map(tuple,fixed));b=set(map(tuple,finalheads))
                assign.append(dict(model=m,fold='all',family='all',old=json.dumps(fixed),new=json.dumps(finalheads),jaccard=len(a&b)/len(a|b)))
            part=[]
            for c in cases:
                g=c['group'];id=c['id'];r=traces.get(id,{});f=follows.get(id,{})
                if src=='history':
                    s=[orig_scores[id]['conditions'][cond]['delta'] for cond in ('orig','flip_premise','irrelevant_ctrl')]
                else:s=c['scores'][m]
                a,b=(r or f)['base'];total=b-a
                row=dict(id=id,model=m,corpus=src,family=c['family'],group=g,actual_wrong=a<0,mode=c.get('mode'),depth=c.get('depth'),gold=c['gold'],orig=a,flip=b,control=s[2],screen_orig=s[0],screen_flip=s[1],sensitivity=abs(s[1]-s[0])-abs(s[2]-s[0]),eligible=abs(total)>=.25,full_effect=total,correct_signed_effect=a-b)
                row['screen_replay_sign_match']=np.sign(s[0])==np.sign(a)
                if src=='proof' and not row['screen_replay_sign_match']:raise AssertionError(('screen/replay',id,m,s[0],a))
                jobs={**r.get('jobs',{}),**f.get('jobs',{})};both=dict(base=[a,b],jobs=jobs)
                def vals(key):
                    x,y=jobs[key];v=((x-a)+(b-y))/2.
                    return v,v/total if abs(total)>=.25 else np.nan
                if src=='proof':
                    oldfam=next((v['crossfit_heads'] for v in content(OLD/'head_assignments.jsonl') if v['model']==m and v['family']==c['family']),fixed)
                    x=set(map(tuple,oldfam));y=set(map(tuple,f['new_heads']))
                    row['jaccard']=len(x&y)/len(x|y)
                    assign.append(dict(model=m,fold=id,family=c['family'],old=json.dumps(oldfam),new=json.dumps(f['new_heads']),jaccard=row['jaccard']))
                if 'identity' in jobs:
                    row['identity_shift']=jobs['identity'][0]-a;row['identity_flip_shift']=jobs['identity'][1]-b
                for key in ('old','oldrand','new','newrand','ov','ovrand'):
                    if key in jobs:
                        row[key+'_transfer'],row[key]=vals(key)
                for key in ('old','new','ov'):
                    if key in row:
                        row[key+'_vs_random']=row[key]-row[key+'rand']
                        row[key+'_abs_vs_random']=abs(row[key+'_transfer'])-abs(row[key+'rand_transfer'])
                if 'new' in row and 'old' in row:row['new_minus_old']=row['new']-row['old']
                if 'rescue0' in jobs:
                    l,k=f['layers'][0];row.update(layer=l,module=k,donor=f['donors'][0]['id'])
                    for action,key in [('rescue','rescue0'),('sham','sham0')]:
                        row[action+'_margin']=jobs[key][0]; row[action+'_gain']=jobs[key][0]-a
                        row[action+'_flip']=int(jobs[key][0]>0)
                    row['gain_vs_random']=row['rescue_gain']-row['sham_gain']
                    row['flip_vs_random']=row['rescue_flip']-row['sham_flip']
                    if src=='natural':
                        row['layer_transfer'],row['layer_recovery']=vals(f'transfer_{l}_{k}')
                        zr,row['layer_random']=vals(f'transferrand_{l}_{k}')
                        row['layer_abs_vs_random']=abs(row['layer_transfer'])-abs(zr)
                        row['layer_vs_random']=row['layer_recovery']-row['layer_random']
                for key,(x,y) in jobs.items():
                    if not key.startswith(('h_','patch_','random_')):
                        joint.append(dict(id=id,family=c['family'],corpus=src,model=m,group=g,operator=key,orig=a,flip=b,patched_orig=x,patched_flip=y,orig_gold_probability=expit(a),patched_orig_gold_probability=expit(x),signed_transfer=vals(key)[0],recovery=vals(key)[1]))
                    if key.startswith('h_'):
                        _,l,h=key.split('_');v,rec=vals(key)
                        heads.append(dict(id=id,family=c['family'],model=m,group=g,layer=int(l),head=int(h),orig_donor_flip=x,flip_donor_orig=y,transfer=v,recovery=rec))
                for t in r.get('trace',f.get('trace',[])):
                    l=t['layer'];tr.append(dict(id=id,family=c['family'],corpus=src,model=m,group=g,layer=l,module=t['kind'],lens_before=t['pre'][0],lens_orig=t['lens'][0],lens_flip=t['lens'][1],lens_change=t['lens'][0]-t['pre'][0],attn_orig=t['attention'][0],mlp_orig=t['mlp'][0],attn_flip=t['attention'][1],mlp_flip=t['mlp'][1],premise_lens=t['lens'][0]-t['lens'][1],premise_lens_change=t['lens'][0]-t['lens'][1]-t['pre'][0]+t['pre'][1],premise_attn=t['attention'][0]-t['attention'][1],premise_mlp=t['mlp'][0]-t['mlp'][1]))
                    for k in ('attention','mlp'):
                        key=f'patch_{l}_{k}'
                        if key in jobs:
                            v,rec=vals(key);z,rand=vals(f'random_{l}_{k}')
                            patches.append(dict(id=id,family=c['family'],corpus=src,model=m,group=g,layer=l,module=k if k=='mlp' else t['kind'],orig_donor_flip=jobs[key][0],flip_donor_orig=jobs[key][1],transfer=v,recovery=rec,random_orig_donor_flip=jobs[f'random_{l}_{k}'][0],random_flip_donor_orig=jobs[f'random_{l}_{k}'][1],random_transfer=z,random_recovery=rand,vs_random=rec-rand))
                part.append(row)
            if src=='proof':
                threshold=max(0,np.median([r['sensitivity'] for r in part if r['group']=='correct'])*.25)
                for r in part:
                    r['type']='I' if r['sensitivity']>threshold else ('II' if r['sensitivity']<=0 else 'weak')
                    r['threshold']=threshold
            cr.extend(part)
            for g,grp in [('all',part),('wrong',[r for r in part if r['actual_wrong']]),('correct',[r for r in part if r['orig']>0])]:
                if not grp:continue
                fields=['old_transfer','new_transfer','ov_transfer','layer_transfer','old_abs_vs_random','new_abs_vs_random','ov_abs_vs_random','layer_abs_vs_random','sensitivity','full_effect','correct_signed_effect','jaccard','old','oldrand','old_vs_random','ov','ovrand','ov_vs_random','new','newrand','new_vs_random','new_minus_old','layer_recovery','layer_random','layer_vs_random']
                if g=='wrong':fields+=['rescue_gain','sham_gain','gain_vs_random','rescue_flip','sham_flip','flip_vs_random']
                for k in fields:
                    if any(k in r for r in grp):add(k,[r.get(k) for r in grp],[r['family'] for r in grp],m,src,g)
                if g=='wrong' and src=='proof':
                    for label in ('I','II','weak'):
                        add('type_'+label,[int(r['type']==label) for r in grp],[r['family'] for r in grp],m,src,g)
    for name,rows in [('case_metrics',cr),('layer_trajectories',tr),('module_patches',patches),('head_patches',heads),('head_assignments',assign),('joint_patches',joint)]:write(name,rows)
    for table,groupby,keys in [(tr,['model','corpus','group','layer'],['lens_orig','lens_flip','attn_orig','mlp_orig','lens_change','premise_lens','premise_lens_change','premise_attn','premise_mlp']),(patches,['model','corpus','group','layer','module'],['recovery','vs_random','transfer']),(heads,['model','group','layer','head'],['recovery'])]:
        for group,df in pd.DataFrame(table).groupby(groupby):
            z=dict(zip(groupby,group));m=z.pop('model');src=z.pop('corpus','proof');g=z.pop('group')
            for key in keys:add(key,df[key],df.family,m,src,g,**z)
    write('bootstrap_metrics',metrics)
if __name__=='__main__':run()
