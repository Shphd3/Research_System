"""Aggregate matched task rows and Wikipedia excerpts, preserving seed/family pairing."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from data_panel import ROOT as DATA,OPTIONS,load_text,load_panel

RESULTS=DATA.parent/'results'
OUT=RESULTS/'qwen'
SEEDS=(17,29,43)
ARMS=('course','shared','readout','oracle','gate','random_oracle','random_gate')
VARIANTS=('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit')
DIST=(0,128,256)
COMP=(('oracle','readout'),('oracle','shared'),('oracle','random_oracle'),('gate','readout'),
      ('gate','random_gate'),('gate','oracle'),('readout','shared'),('shared','course'),
      ('oracle','course'),('gate','course'),('readout','course'))
TITLE={'course':'Shared retrieval course','shared':'Shared Q/O','readout':'Oracle final readout','oracle':'Oracle Q/O',
       'gate':'Learned Q/O','random_oracle':'Random Q/O (oracle load)','random_gate':'Random Q/O (gate load)'}


def ci(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2:raise ValueError(x.shape)
    rng=np.random.default_rng(120303)
    si=rng.integers(x.shape[0],size=(1000,x.shape[0],1)); gi=rng.integers(x.shape[1],size=(1000,1,x.shape[1]))
    lo,hi=np.quantile(x[si,gi].mean((1,2)),[.025,.975])
    return dict(mean=float(x.mean()),lo=float(lo),hi=float(hi))


def group(values,fam,mask):
    return np.stack([values[:,mask&(fam==f)].mean(1) for f in sorted(np.unique(fam[mask]))],axis=1)


def write(path,rows):
    if not rows:raise ValueError('Empty table '+str(path))
    with path.open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


def panel_outputs(dist):
    outputs={a:{pred:{} for pred in ('pred4','pred16','pred_vocab')} for a in ARMS}
    extra={}
    for v in VARIANTS:
        seeds={}
        for s in SEEDS:
            with np.load(OUT/f'experts_{s}'/f'd{dist}_{v}.npz') as dp:
                keys=['family_id','frequency','combo_id','row_id','answer_ids','candidate_ids']
                seeds[s]={k:dp[k] for k in keys}
                for a in ARMS:
                    for k in ('pred4','pred16','pred_vocab','route','p4','p_vocab','fp32_check_diff','fp32_max_abs','scores16'):
                        seeds[s][a+'__'+k]=dp[a+'__'+k]
        for a in ARMS:
            for pred in outputs[a]:
                outputs[a][pred][v]=np.stack([seeds[s][a+'__'+pred]==seeds[s]['answer_ids'] for s in SEEDS])
        extra[v]=seeds
    first=extra['orig'][SEEDS[0]]
    for seeds in extra.values():
        for s in SEEDS:
            for k in ('family_id','frequency','combo_id','row_id','candidate_ids'):
                if not np.array_equal(seeds[s][k],first[k]):raise ValueError('Paired alignment mismatch '+k)
    return outputs,extra


def metrics_and_case_data():
    summaries=[];diffs=[];rou=[];conf=[];loads=[];precision=[];near_ties=[];caseouts=[];casepairs=json_rows()
    for d in DIST:
        pred,extra=panel_outputs(d)
        meta=extra['orig'][17];fam=meta['family_id'];fs=meta['frequency']
        for scope,mask in [('all',np.ones(len(fs),bool)),('high',fs==16),('rare',fs==1)]:
            for output in ('pred4','pred16','pred_vocab'):
                vals={a:{'accuracy':p[output]['orig'],'key_edit_success':p[output]['orig']&p[output]['key_edit'],
                         'control_stability_same_base':p[output]['orig']&p[output]['irrel_edit'],
                         'control_stability_exact_distance':p[output]['matched_ctrl_orig']&p[output]['matched_ctrl_edit'],
                         'key_edit_accuracy':p[output]['key_edit'],'irrelevant_edit_accuracy':p[output]['irrel_edit']}
                      for a,p in pred.items()}
                for a,metrics in vals.items():
                    for key,y in metrics.items():
                        summaries.append(dict(distance=d,scope=scope,n_per_seed=int(mask.sum()),arm=a,score=output,metric=key,
                                               **ci(group(y,fam,mask))))
                for a,b in COMP:
                    for key in vals[a]:
                        delta=vals[a][key].astype(float)-vals[b][key].astype(float)
                        diffs.append(dict(distance=d,scope=scope,n_per_seed=int(mask.sum()),arm=a,control=b,score=output,metric=key,
                                          **ci(group(delta,fam,mask))))
        for v,seeds in extra.items():
            for s,z in seeds.items():
                for a in ARMS:
                    precision.append(dict(seed=s,distance=d,variant=v,arm=a,n=len(fs),fp32_rank_mismatches=int(z[a+'__fp32_check_diff'].sum()),
                                          max_contender_delta=float(z[a+'__fp32_max_abs'].max())))
                    for i in np.flatnonzero(z[a+'__fp32_check_diff']):
                        options=z[a+'__scores16'][i].reshape(4,4)[fam[i]];order=np.argsort(options)
                        near_ties.append(dict(seed=s,distance=d,variant=v,arm=a,row_id=int(z['row_id'][i]),frequency=int(fs[i]),
                                              best=int(order[-1]),runner_up=int(order[-2]),margin=float(options[order[-1]]-options[order[-2]])))
        if d==0:
            routevec={}
            for a in ('oracle','readout','gate','random_oracle','random_gate'):
                values=defaultdict_list()
                for s in SEEDS:
                    r=extra['orig'][s][a+'__route'];h=np.zeros((4,4),float);l=np.zeros_like(h);cm=np.zeros_like(h)
                    np.add.at(h,(fam[fs==16],r[fs==16]),1);np.add.at(l,(fam[fs==1],r[fs==1]),1);np.add.at(cm,(fam,r),1)
                    for f in range(4):
                        for j in range(4):conf.append(dict(seed=s,arm=a,family=f,expert=j,count=int(cm[f,j]),high=int(h[f,j]),rare=int(l[f,j])))
                    hp=h/h.sum(1,keepdims=True);lp=l/l.sum(1,keepdims=True);same=(hp*lp).sum(1)
                    for subset,cmat in [('all',cm),('high',h),('rare',l)]:
                        mass=cmat.sum(0)/cmat.sum()
                        entropy=float(-np.sum(mass[mass>0]*np.log(mass[mass>0])))
                        loads.append(dict(seed=s,arm=a,scope=subset,n=int(cmat.sum()),
                                          **{f'leaf_{i}':float(mass[i]) for i in range(4)},effective_leaves=float(np.exp(entropy))))
                    other=np.array([(hp[f]@lp[np.arange(4)!=f].T).mean() for f in range(4)])
                    # Find the family/leaf permutation on frequent test rows only;
                    # apply it unchanged to disjoint rare rows for interpretation.
                    perm=max(itertools.permutations(range(4)),key=lambda p:sum(h[f,p[f]] for f in range(4)))
                    values['same_minus_different'].append(same-other);values['same_family_high_rare'].append(same)
                    values['high_to_rare_rule_assignment'].append(np.array([lp[f,perm[f]] for f in range(4)]))
                routevec[a]=values
                for metric,vv in values.items():rou.append(dict(arm=a,control='',metric=metric,**ci(vv)))
            for a,b in (('gate','random_gate'),('oracle','random_oracle')):
                for metric in routevec[a]:
                    rou.append(dict(arm=a,control=b,metric=metric,**ci(np.asarray(routevec[a][metric])-np.asarray(routevec[b][metric]))))
            for doc in casepairs:
                i=doc['row_id'];f=doc['family_id'];choices=OPTIONS[f]
                for s in SEEDS:
                    for a in ARMS:
                        out=dict(case=doc['id'],family=f,frequency=doc['frequency'],seed=s,arm=a,
                                 question=doc['question'],u=doc['u'],orig=doc['versions']['orig']['text'],
                                 key_edit=doc['versions']['key_edit']['text'],irrel_edit=doc['versions']['irrel_edit']['text'])
                        for v in ('orig','key_edit','irrel_edit'):
                            z=extra[v][s];logits=z[a+'__scores16'][i].reshape(4,4)[f];p=np.exp(logits-logits.max());p/=p.sum()
                            gold_index=int(np.flatnonzero(z['candidate_ids']==z['answer_ids'][i])[0]);label=gold_index%4
                            out[v+'_gold']=choices[label];out[v+'_pred']=choices[int(p.argmax())];out[v+'_gold_probability']=float(p[label])
                            blind=z[a+'__scores16'][i];bp=np.exp(blind-blind.max());bp/=bp.sum()
                            out[v+'_pred16']=OPTIONS[int(bp.argmax())//4][int(bp.argmax())%4]
                            out[v+'_gold_probability16']=float(bp[gold_index]);out[v+'_gold_probability_vocab']=float(z[a+'__p_vocab'][i])
                            out[v+'_route']=int(z[a+'__route'][i]);out[v+'_probabilities']=dict(zip(choices,p.tolist()))
                        caseouts.append(out)
    for name,rows in [('performance.csv',summaries),('paired_differences.csv',diffs),('routes.csv',rou),('confusion.csv',conf),
                      ('routing_loads.csv',loads),('fp32_checks.csv',precision)]:write(OUT/name,rows)
    if near_ties:write(OUT/'fp32_ties.csv',near_ties)
    (OUT/'case_pairs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in caseouts))
    return summaries,diffs,rou


def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)


def json_rows():
    rows=load_text('test');selection=[]
    precommitted=json.loads((DATA/'case_pairs.json').read_text())['pairs']
    for pair in precommitted:
        for label in ('common','rare'):
            doc=rows[pair[label+'_row']]
            if doc['id']!=pair[label+'_id'] or doc['family_id']!=pair['family']:raise ValueError('Case ID mismatch')
            selection.append(doc)
    return selection


def wiki():
    data=[];summary=[]
    for s in SEEDS:
        with np.load(OUT/f'experts_{s}'/'wikipedia.npz') as z:
            meta=z['wiki_domain']
            keys=[k for k in z.files if k not in ('wiki_row','wiki_domain') and not k.endswith('_route')]
            data.append({a:z[a].mean(1) for a in keys})
    for a in data[0]:
        vals=np.stack([x[a] for x in data]);stat=group(vals,meta,np.ones(len(meta),bool))
        summary.append(dict(arm=a,control='',metric='NLL',n_positions=13824,**ci(stat)))
        for b in ('frozen_native','course'):
            ref=np.stack([x[b] for x in data]);mask=np.ones(len(meta),bool)
            summary.append(dict(arm=a,control=b,metric='delta_NLL',n_positions=13824,**ci(group(vals-ref,meta,mask))))
    for a,b in COMP:
        if b=='course':continue
        paired=np.stack([x[a]-x[b] for x in data])
        summary.append(dict(arm=a,control=b,metric='delta_NLL',n_positions=13824,**ci(group(paired,meta,np.ones(len(meta),bool)))))
    write(OUT/'wikipedia.csv',summary)
    return summary


def curves():
    rows=[];hits=[];gate=[];train_rows=[];course_rows=[]
    for s in SEEDS:
        cfg=json.loads((OUT/f'course_{s}'/'result.json').read_text());gate.append(cfg)
        ch=json.loads((OUT/f'course_{s}'/'validation.json').read_text())
        for rr in ch:
            tr=rr.get('train_probe',{})
            course_rows.append(dict(seed=s,step=rr['step'],input_tokens=rr['input_tokens'],targets=rr['targets'],
                                    val_high=rr['high_pred4'],val_rare=rr['rare_pred4'],val_all16=rr['all_pred16'],val_u4=rr['all_u4'],
                                    train_high=tr.get('high_pred4',''),train_rare=tr.get('rare_pred4','')))
        history=json.loads((OUT/f'experts_{s}'/'validation.json').read_text())
        tlog=OUT/f'experts_{s}'/'train_probe.json'
        if tlog.exists():
            for r in json.loads(tlog.read_text()):
                train_rows.append(dict(seed=s,arm=r['arm'],step=r['step'],answer_tokens=r['supervised_tokens'],input_tokens=r['input_tokens'],
                                       high=r['high_pred4'],rare=r['rare_pred4'],high16=r['high_pred16'],rare16=r['rare_pred16']))
        for a in ARMS:
            seq=[r for r in history if r['arm']==a]
            for r in seq:rows.append(dict(seed=s,arm=a,step=r['step'],answer_tokens=r['supervised_tokens'],input_tokens=r['input_tokens'],
                                           high=r['high_pred4'],rare=r['rare_pred4'],high16=r['high_pred16'],rare16=r['rare_pred16']))
            hit=next((r for r in seq if r['rare_pred4']>=.70),None)
            sustained=next((second for first,second in zip(seq,seq[1:]) if min(first['rare_pred4'],second['rare_pred4'])>=.70),None)
            preceding=next((seq[i-1]['input_tokens'] if i else 0 for i,r in enumerate(seq) if r is hit),None)
            hits.append(dict(seed=s,arm=a,validation_rare_items=64,first_observed_step=hit['step'] if hit else '',
                             paired_previous_observation_input_tokens=preceding if hit else '',
                             input_tokens=hit['input_tokens'] if hit else '',inc_course_input_tokens=cfg['input_tokens']+hit['input_tokens'] if hit else '',
                             sustained_second_observed_step=sustained['step'] if sustained else '',
                             sustained_second_input_tokens=sustained['input_tokens'] if sustained else '',
                             max_input_tokens=seq[-1]['input_tokens'],threshold=.70))
    write(OUT/'learning_curves.csv',rows);write(OUT/'threshold70.csv',hits)
    if train_rows:write(OUT/'train_curves.csv',train_rows)
    write(OUT/'course_curves.csv',course_rows)
    val=load_panel('val');vrows=[]
    vals={}
    for s in SEEDS:
        with np.load(OUT/f'course_{s}'/'validation_full.npz') as x:
            vals[s]={k:x[k] for k in ('pred4','pred16','pred_vocab','pred_u','pred_y_given_u')}
    for metric in vals[SEEDS[0]]:
        label='u_ids' if metric=='pred_u' else 'answer_ids'
        yy=np.stack([vals[s][metric]==val[label] for s in SEEDS])
        for scope,mask in [('all',val['family_id']>=0),('high',val['frequency']==16),('rare',val['frequency']==1)]:
            vrows.append(dict(metric=metric,scope=scope,n_per_seed=int(mask.sum()),**ci(group(yy,val['family_id'],mask))))
    write(OUT/'course_validation_ci.csv',vrows)
    (OUT/'course_gates.json').write_text(json.dumps(gate,indent=2)+'\n')
    return gate


def figure(summaries,diffs,wikirows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    specs={'course':('Shared course only','#5c6162','o',':'),
           'shared':('Shared Q/O','#287599','s','-'),
           'readout':('Oracle final readout','#aa5020','^','-'),
           'oracle':('Oracle Q/O','#00755a','D','-'),
           'gate':('Learned Q/O','#5a57ad','o','-'),
           'random_oracle':('Random Q/O · oracle load','#8d7448','v','--'),
           'random_gate':('Random Q/O · learned load','#8c9398','X','--')}
    def rec(d,arm,metric,scope='rare'):
        return next(q for q in summaries if int(q['distance'])==d and q['arm']==arm and q['metric']==metric and q['scope']==scope and q['score']=='pred4')
    fig=plt.figure(figsize=(14.6,4.95),layout='constrained')
    grid=fig.add_gridspec(2,3,height_ratios=[1,.12],width_ratios=[1,1.48,1.08])
    ax=[fig.add_subplot(grid[0,i]) for i in range(3)]
    caption=fig.add_subplot(grid[1,:]);caption.axis('off')
    caption.text(0,.76,'Accuracy uses 1,024 rare test questions per seed. Intervals are paired 95% bootstrap intervals over three seeds and four retrieval families (nine Wikipedia domains for NLL).',
                 color='#454b52',size=8.6,va='center')
    caption.text(0,.18,'On Wikipedia, oracle-trained models use the learned gate. Random controls match the named router’s leaf counts at the same prefix length.',
                 color='#454b52',size=8.6,va='center')
    arms=list(specs);labels=[specs[a][0] for a in arms];x=np.arange(len(arms));r=[rec(0,a,'accuracy') for a in arms]
    def point(axis,v,j,a):
        mu,lo,hi=(float(v[k]) for k in ('mean','lo','hi'));_,color,marker,_=specs[a]
        axis.errorbar(mu,j,xerr=[[max(0,mu-lo)],[max(0,hi-mu)]],fmt=marker,color=color,capsize=4,
                      markersize=7,mew=1.4,mfc='white' if a=='course' else color)
    for i,(a,v) in enumerate(zip(arms,r)):
        point(ax[0],v,i,a)
    ax[0].set_yticks(x,labels);ax[0].invert_yaxis();ax[0].set_xlim(max(0,np.floor(min(float(v['lo']) for v in r)*20)/20-.01),1.005)
    ax[0].xaxis.set_major_formatter(PercentFormatter(1))
    ax[0].set_xlabel('Rare original accuracy');ax[0].set_title('a  Retrieval experts vs readout',loc='left')
    lower=1.
    for a in ('shared','readout','oracle','gate','random_oracle','random_gate'):
        rr=[rec(d,a,'key_edit_success') for d in DIST]
        yy,lo,hi=(np.array([float(v[k]) for v in rr]) for k in ('mean','lo','hi'))
        lower=min(lower,lo.min())
        label,color,marker,style=specs[a]
        ax[1].plot(DIST,yy,marker=marker,markersize=5,lw=1.7,ls=style,label=label,color=color)
        ax[1].fill_between(DIST,lo,hi,color=color,alpha=.055)
    ax[1].set_ylim(max(0,np.floor(lower*20)/20-.04),1.005);ax[1].yaxis.set_major_formatter(PercentFormatter(1));ax[1].set_xticks(DIST);ax[1].set_xlabel('Added distractor tokens')
    ax[1].set_ylabel('Rare pairs both correct');ax[1].set_title('b  Critical fact swaps',loc='left')
    ax[1].legend(fontsize=7.7,loc='lower left',ncol=2,columnspacing=1.2,handlelength=1.6,frameon=False)
    for j,a in enumerate(arms):
        v=next(v for v in wikirows if v['arm']==a and v['control']=='frozen_native')
        point(ax[2],v,j,a)
    ax[2].axvline(0,color='#6e7980',lw=1,ls=':');ax[2].set_yticks(x,labels);ax[2].invert_yaxis()
    ax[2].set_xlabel('NLL change from frozen Qwen (nat/token)');ax[2].set_title('c  General language retention',loc='left')
    for a in ax:
        a.spines[['top','right']].set_visible(False);a.tick_params(labelsize=8);a.grid(alpha=.13,axis='x')
    stem=RESULTS/'fig4_qwen_transfer_distance'
    for ext in ('png','pdf'):fig.savefig(stem.with_suffix('.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    summaries,diffs,rou=metrics_and_case_data();w=wiki();g=curves();figure(summaries,diffs,w)
    from qwen_report import main as report
    report()
    print('Qwen complete',[(x['seed'],x['step'],x['gate']) for x in g],flush=True)
    for r in diffs:
        if r['arm']=='oracle' and r['control']=='readout' and r['scope']=='rare' and r['score']=='pred4' and r['metric']=='accuracy' and r['distance']==0:print(r)
    for r in w:
        if r['control']=='frozen_native' and r['arm'] in ('oracle','gate','readout','course'):print(r)


if __name__=='__main__':
    import argparse
    import time
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true',help='Wait for all three test and Wikipedia result manifests')
    if parser.parse_args().wait:
        while not all((OUT/f'experts_{s}'/'result.json').is_file() for s in SEEDS):
            time.sleep(20)
        # Take up reporting changes made while the accelerator jobs ran.
        import os,sys
        os.execv(sys.executable,[sys.executable,__file__])
    main()
