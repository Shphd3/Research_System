"""Commit DEV choices to immutable files before loading any confirmation scores."""
from util import *
from real_results import verify,dump
import csv,sys
FIELDS=('entire','tail','first','choice')
RISK='risk_all_10_'
POST='study_post_4_128_gridpast1'
def get(stage):
    d=ROOT/'remote'/stage
    cert=json.load(open(d/'execution_certificate.json'))
    assert cert['job']['state']=='SUCCEEDED'
    out=d/'results/dev_choice'
    man=verify(out)
    assert man['partition']=='dev' and man['targets']==sha(ROOT/'text/dev.npy')
    cfg=cert['train_config'];assert len(cfg['seeds'])==1
    seed=cfg['seeds'][0]
    a={}
    for arm in sum(cfg['queues'],[]):
        k=f's{seed}_{arm}'
        obj=json.load(open(out/(k+'.json')))
        met=json.load(open(d/'results/train'/k/'metrics.json'))
        assert obj['model_sha']==met['checkpoint']['sha256']
        assert met['budget']==52650496 and met['seed']==seed
        a[arm]={f:obj[f] for f in FIELDS}
        a[arm].update(params=met['params'],train_seconds=met['train_seconds'],arm=arm,positions=obj['positions'])
    assert len({r['positions'] for r in a.values()})==1
    return a

def syn(pair=('s13ar','s13br')):
    data=[]
    for t in pair:
        p=ROOT/(t+'_dev_badge')
        assert verify(p)['split']=='dev'
        data.append({r['arm']:r for r in csv.DictReader(open(p/'scores.csv'))})
    return data

def qualify(r):
    return float(r['regular'])>=.99 and min(float(r[k]) for k in ('badge','flag','read','write'))>=.90
def win(pool):
    if not pool:return None
    best=min(t['entire'] for t in pool)
    candidates=[t for t in pool if t['entire']<=best+.003]
    return min(candidates,key=lambda x:(x['first'],x['entire'],x['arm']))['arm']
def r13(a):
    pairs=syn()
    candidates=["risk_all_10_operator_sig_diff_unit_4_128_gridpast1","risk_all_10_operator_sig_diff_free_4_128_gridpast1","risk_all_10_operator_sig_both_unit_4_128_gridpast1","risk_all_10_operator_sig_both_free_4_128_gridpast1","risk_all_10_operator_gated_diff_unit_4_128_gridpast1","risk_all_10_operator_gated_diff_free_4_128_gridpast1","risk_all_10_operator_gated_both_unit_4_128_gridpast1","risk_all_10_operator_gated_both_free_4_128_gridpast1","risk_all_10_operator_post_both_unit_4_128_gridpast1","risk_all_10_operator_flat_both_unit_4_128_gridpast1","risk_all_10_operator_sig_local_unit_4_128_gridpast1","risk_all_10_operator_gated_local_unit_4_128_gridpast1","risk_all_10_queries_sig_diff_4_32_gridpast1"]
    refs=[RISK+'dense',RISK+'gridpast1']
    for name,r in a.items():
        cand=name in candidates
        r['candidate']=cand
        r['pass_badge']=cand and all(qualify(p[name]) for p in pairs)
        r['pass_real']=all(r[k]<a[b][k] for k in FIELDS for b in refs)
    main=win([r for r in a.values() if r['pass_badge'] and r['pass_real']])
    return dict(main=main,real_only=win([r for r in a.values() if r['candidate'] and r['pass_real']]),
                raw_winner=min(a,key=lambda k:a[k]['entire']),refs=refs)

def f2(a):
    refs=[RISK+'fair_top_plain_'+b+'_'+POST for b in ('raw','bal','aux')]
    target={k:min(a[t][k] for t in refs) for k in FIELDS}
    conditional=np.mean([a[t]['choice'] for t in refs])
    candidates=[]
    for name,r in a.items():
        candidate=bool(name.startswith((RISK+'fair_',RISK+'grouped_')) and name.endswith(POST)
                       and name not in refs and 'replay_' not in name)
        r['excess']=sum(r[k]-target[k] for k in FIELDS[:3])
        r['candidate']=candidate
        r['pass_real']=all(r[k]<target[k] for k in FIELDS[:3]) and r['choice']<=conditional
        if candidate:candidates.append(r)
    return dict(main=win([r for r in candidates if r['pass_real']]),
               closest=min(candidates,key=lambda r:r['excess'])['arm'],refs=refs,
               strongest_base=min(refs,key=lambda k:a[k]['entire']),target=target,threshold_choice=conditional)

def r15(a):
    pairs=syn(('f3ar','f3br'))
    refs=[RISK+'dense',RISK+'gridpast1']
    post=RISK+POST
    candidates=[]
    for name,r in a.items():
        cand=bool(name.startswith(RISK+'feature_') and '_static_' not in name)
        r['candidate']=cand
        r['pass_badge']=cand and all(qualify(p[name]) for p in pairs)
        r['pass_gain']=cand and all(float(p[name]['only_gain'] or 0)>=.90 for p in pairs)
        r['pass_real']=all(r[k]<a[b][k] for k in FIELDS for b in refs) and all(r[k]<a[post][k] for k in FIELDS[:3])
        if cand:candidates.append(r)
    assert len(candidates)==20
    valid=[r for r in candidates if r['pass_badge'] and r['pass_real']]
    return dict(main=win(valid),gain=win([r for r in valid if r['pass_gain']]),
                real_only=win([r for r in candidates if r['pass_real']]),
                raw_winner=min(a,key=lambda k:a[k]['entire']),refs=refs,post=post)

def f4(a):
    base='aligned_fair_top_plain_'
    standard=[r+base+b+'_'+h for r in ['',RISK] for b in ('raw','bal','aux') for h in ('dense','wider112')]
    address=[RISK+base+b+'_gridpast1' for b in ('raw','bal','aux')]
    def target(names):
        return {k:(min(a[n][k] for n in names) if k!='choice' else float(np.mean([a[n][k] for n in names]))) for k in FIELDS}
    t1,t2=target(standard),target(address)
    def better(r,t):
        return all(r[k]<t[k] for k in FIELDS[:3]) and r['choice']<=t['choice']
    cand=[]
    for name,r in a.items():
        r['candidate']=name.startswith(RISK+base) and '_lean_' in name and name.endswith('_gridpast1')
        r['stronger_std']=better(r,t1)
        r['stronger_addr']=better(r,t2)
        r['gap']=sum(r[k]-min(t1[k],t2[k]) for k in FIELDS[:3])
        if r['candidate']:cand.append(r)
    assert len(cand)==30
    one=[r for r in cand if r['stronger_std']]
    return dict(main=win([r for r in one if r['stronger_addr']]),std=win(one),
            closest=min(cand,key=lambda r:r['gap'])['arm'],standard=standard,address=address,
            strongest_base=min(standard,key=lambda k:a[k]['entire']),t1=t1,t2=t2)
def f5(a):
    front=RISK+'aligned_fair_top_plain_'
    head=front+'bal_'
    refs=[front+b+'_study_'+r+'_gridpast1' for b in ('raw','bal','aux')
          for r in ('select_1_128','post_4_128')]
    pool=[]
    for name,r in a.items():
        r['candidate']=name.startswith(head+'assoc_') and '_tied_' not in name
        if not r['candidate']:continue
        _,w,k,mode,n,dim,sub=name[len(head):].split('_')
        assert sub=='gridpast1' and int(dim)==128
        tied=name.replace('_'+mode+'_','_tied_')
        same=head+'study_'+w+'_1_'+dim+'_'+sub
        wider=head+'study_'+w+'_1_'+str(128+2*int(n))+'_'+sub
        controls=list(dict.fromkeys(refs+[tied,same,wider]))
        delta=lambda targets: [r[j]-min(a[t][j] for t in targets) for j in FIELDS[:3]]
        vals=delta(controls)
        r['gap']=sum(vals)
        r['pass_real']=max(vals)<0 and r['choice']<=np.mean([a[t]['choice'] for t in controls])
        r['tied']=tied
        r['wider']=wider
        r['memory_only']=max(delta([tied,same,wider]))<0
        pool.append(r)
    assert len(pool)==20
    return dict(main=win([r for r in pool if r['pass_real']]),
          restricted=win([r for r in pool if r['memory_only']]),closest=min(pool,key=lambda r:r['gap'])['arm'],
          shared_refs=refs,raw_winner=min(a,key=lambda k:a[k]['entire']))

def f6(a):
    op='operator_gated_both_unit_4_128_gridpast1'
    s='aligned_fair_top_plain_'
    base=s+'bal_'+op
    ref=[RISK+s+b+'_'+op for b in ['raw','bal','aux']]
    comp=[RISK+s+'bal_'+x for x in [op.replace('_4_128_','_1_137_'),op.replace('operator','nonlinear'),op.replace('operator','average')]]
    shuf=RISK+'coach_shuffle_25_25_50_16_'+base
    candidate=[]
    for key,r in a.items():
        r['candidate']=key.startswith(RISK+'coach_') and 'shuffle_' not in key and key.endswith(base)
        if not r['candidate']:continue
        ref0=ref+[shuf]
        r['pass_base']=all(r[j]<min(a[k][j] for k in ref0) for j in FIELDS[:3])
        r['pass_real']=all(r[j]<min(a[k][j] for k in ref0+comp) for j in FIELDS[:3]) and r['choice']<=np.mean([a[k]['choice'] for k in ref0+comp])
        r['gap']=sum(r[j]-min(a[k][j] for k in ref0+comp) for j in FIELDS[:3])
        candidate.append(r)
    return dict(main=win([r for r in candidate if r['pass_real']]),
                partial=win([r for r in candidate if r['pass_base']]),
                closest=min(candidate,key=lambda r:r['gap'])['arm'],
                base=ref,controls=comp,shuffled=shuf,raw_winner=min(a,key=lambda k:a[k]['entire']))

def f7(a):
    primary=RISK+'aligned_fair_top_plain_'
    front=primary+'bal_'
    controls=[front+'operator_gated_both_unit_1_146_gridpast1',front+'nonlinear_gated_both_unit_4_128_gridpast1']
    controls += [primary+b+'_'+h for b in ('raw','bal','aux') for h in ('wider1048','operator_gated_both_unit_4_128_gridpast1')]
    all_c=[]
    for name,r in a.items():
        r['candidate']=name.startswith(front+'persist_') and '_dynamic_' in name
        if not r['candidate']:continue
        static=name.replace('_dynamic_','_static_')
        refs=controls+[static]
        r['pass_static']=all(r[j]<a[static][j] for j in FIELDS[:3])
        r['pass_real']=all(r[j]<min(a[k][j] for k in refs) for j in FIELDS[:3]) and r['choice']<=np.mean([a[k]['choice'] for k in refs])
        r['gap']=sum(r[j]-min(a[k][j]for k in refs) for j in FIELDS[:3])
        all_c.append(r)
    assert len(all_c)==20
    return dict(main=win([r for r in all_c if r['pass_real']]),partial=win([r for r in all_c if r['pass_static']]),
              closest=min(all_c,key=lambda r:r['gap'])['arm'],refs=controls,raw_winner=min(a,key=lambda k:a[k]['entire']))

def f8(a):
    families={}
    accepted=[]
    for risk,h in [('', 'dense'),(RISK,'operator_gated_both_unit_4_128_gridpast1'),(RISK,POST)]:
        prefix=risk+'aligned_grouped_32_'
        std=[risk+'aligned_fair_top_plain_'+b+'_'+h for b in ('raw','bal','aux')]
        top=[prefix+'top_plain_'+b+'_soft_'+h for b in ('raw','bal','aux') if prefix+'top_plain_'+b+'_soft_'+h in a]
        candidates=[]
        for name,r in a.items():
            if not (name.startswith(prefix+'refine') and name.endswith('_soft_'+h)):continue
            style=name[len(prefix):].split('_')[0]
            suffix='st100' if style.endswith('st100') else 'st25' if style.endswith('st25') else ''
            direct=name.replace('_'+style+'_','_direct'+suffix+'_')
            controls=std+top+[direct]
            if suffix: controls+=[name.replace('_'+style+'_','_first'+suffix+'_')]
            def beat(refs):
                return (all(r[j]<min(a[k][j] for k in refs) for j in FIELDS[:3]) and
                    r['choice']<=np.mean([a[k]['choice'] for k in refs]))
            r['candidate']=True
            r['pass_std']=beat(std)
            r['pass_real']=beat(controls)
            r['pass_extra']=beat([direct])
            r['excess']=sum(r[j]-min(a[k][j] for k in controls) for j in FIELDS[:3])
            candidates.append(r)
            if r['pass_real']:accepted.append(name)
        families[h]=dict(main=win([r for r in candidates if r['pass_real']]),
                     partial=win([r for r in candidates if r['pass_std']]),
                     closest=min(candidates,key=lambda k:k['excess'])['arm'],standards=std,top=top)
    assert len(a)==58
    return dict(main=families['dense']['main'],families=families,all_passed=accepted)
def f9(a):
    import re
    families={}
    for risk,h in [('', 'dense'),(RISK,'feature_gatep_both_top32_256_128_gridpast1')]:
        stem=risk+'aligned_grouped_32_'
        suf='_plain_bal_soft_'+h
        std=[risk+'aligned_fair_top_plain_'+b+'_'+h for b in ('raw','bal','aux')]
        refs=std+[stem+'top'+suf]
        candidates=[]
        for name,r in a.items():
            if not (name.startswith(stem+'fc') and name.endswith(suf)):continue
            m=re.fullmatch(r'(split|assist|prior)d1c(0|1|10)',name[len(stem+'fc'):-len(suf)])
            if not m:continue
            mode,c=m.groups()
            same=stem+'fc'+mode+'d0c'+c+suf
            controls=refs+[same]+[stem+'fc'+k+'d1c'+c+suf for k in ('sum','innov','reserve')]
            if c!='0':controls.append(stem+'fc'+mode+'d1c0'+suf)
            def beat(q):
                return (all(r[k]<min(a[s][k]for s in q)for k in FIELDS[:3]) and
                    r['choice']<=np.mean([a[s]['choice']for s in q]))
            r['pass_base']=beat(refs)
            r['pass_real']=beat(controls)
            r['excess']=sum(r[k]-min(a[s][k]for s in controls)for k in FIELDS[:3])
            candidates.append(r)
        families[h]=dict(main=win([r for r in candidates if r['pass_real']]),
                         partial=win([r for r in candidates if r['pass_base']]),
                         closest=min(candidates,key=lambda r:r['excess'])['arm'],controls=refs)
    assert len(a)==60
    return dict(main=families['dense']['main'],families=families)

def f10(a):
    """Two nominees in advance. Neither is selected by its score on this stream."""
    f=RISK+'aligned_fair_top_plain_'
    primary=f+'bal_'
    g=RISK+'aligned_grouped_32_top_plain_bal_soft_'
    orig='operator_gated_both_unit_4_128_gridpast1'
    inv='innov_inverse_err_0_4_128_gridpast1'
    standards=lambda head:[f+x+'_'+head for x in ['raw','bal','aux']]
    base=sum([standards(h) for h in ['dense','wider1048','wider1504',orig]],[])
    def stats(name,against):
        assert name not in against
        dif={k:a[name][k]-min(a[v][k] for v in against) for k in FIELDS}
        return dict(against=against,max_gap=dif,pass_all=all(v<0 for v in dif.values()))
    rows={}
    for cond in ('lift','exp'):
        tail=cond+'_err_0_4_128_gridpast1'
        main='innov_'+tail
        for pre in (primary,g):
            name=pre+main
            r=a[name]
            read=[pre+'onefn_'+fn+'_'+tail for fn in ('nonlinear','average')]+[name.replace('_4_128','_1_137')]
            checks=dict(combined=stats(name,base),writing=stats(name,[pre+orig,pre+inv]),reading=stats(name,read))
            if pre==g:checks['ffn']=stats(name,standards(main))
            rows[name]=checks
            r.update(candidate=True,pass_real=all(v['pass_all'] for v in checks.values()),
                     **{'pass_'+k:v['pass_all'] for k,v in checks.items()})
    assert len(a)==65
    return dict(main=[name for name in rows if a[name]['pass_real']],nominees=rows,
                raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(base,key=lambda x:a[x]['entire']))

def f11(a):
    """Preregistered DEV checks, keep benefit of the whole stack separate from routing."""
    root=RISK+'aligned_fair_top_plain_'
    bal=root+'bal_'
    grouped=RISK+'aligned_grouped_32_top_plain_bal_soft_'
    exp='innov_exp_err_0_4_128_gridpast1'
    sphere='contrast_sphere_100_25_exp_err_4_128_gridpast1'
    strong=[root+b+'_'+h for h in ['dense','wider1048','wider1504'] for b in ('bal','aux','raw')]
    others=[bal+h for h in ['operator_gated_both_unit_4_128_gridpast1',
                       'assoc_select_both_center_8_128_gridpast1','onefn_nonlinear_exp_err_0_4_128_gridpast1',
                       'onefn_average_exp_err_0_4_128_gridpast1','innov_exp_err_0_1_137_gridpast1']]
    series={}
    def assess(k,refs):
        assert k not in refs and refs
        gaps={m:a[k][m]-min(a[o][m] for o in refs) for m in FIELDS}
        return dict(controls=refs,gaps=gaps,passed=max(gaps.values())<0)
    for pre in [bal,grouped]:
        ref=pre+exp
        k=pre+sphere
        route=[ref,pre+sphere.replace('sphere_100','temp_50'),pre+sphere.replace('sphere','normsoft')]
        series[k]=dict(route=assess(k,route))
        if pre==grouped:
            series[k]['ffn']=assess(k,[root+b+'_'+sphere for b in ('bal','aux','raw')])
    for base in [sphere,exp]:
        k=RISK+'matchup_cross_public_200_32_'+(bal+base)[len(RISK):]
        ref=[bal+base]+[k.replace('matchup_cross_',f'matchup_{v}_') for v in ('shuffle','self','state','error')]
        series[k]=dict(alignment=assess(k,ref))
    for k,m in series.items():
        m.update(standard=assess(k,strong),readout=assess(k,others))
        a[k].update(candidate=True,pass_real=all(p['passed'] for p in m.values()))
    assert len(a)==58
    return dict(main=win([a[k] for k in series if a[k]['pass_real']]),nominees=series,
                raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(strong,key=lambda x:a[x]['entire']),
                exploratory=win([r for k,r in a.items() if '_contrast_' in k or '_matchup_' in k]))

def f12(a):
    """Each predeclared correction must beat matched interference controls."""
    cfg={
        2:'risk_all_10_aligned_fair_top_plain_raw_dense',
        3:'risk_all_10_aligned_fair_top_plain_bal_dense',
        4:'risk_all_10_aligned_fair_top_plain_aux_dense',
        9:'risk_all_10_aligned_fair_top_plain_raw_pairedwidth',
        10:'risk_all_10_aligned_fair_top_plain_bal_pairedwidth',
        11:'risk_all_10_aligned_fair_top_plain_aux_pairedwidth',
        12:'risk_all_10_aligned_fair_top_plain_raw_wider1504',
        13:'risk_all_10_aligned_fair_top_plain_bal_wider1504',
        14:'risk_all_10_aligned_fair_top_plain_aux_wider1504',
        27:'risk_all_10_aligned_fair_top_plain_bal_study_select_1_144_gridpast1',
        29:'risk_all_10_aligned_grouped_32_top_plain_bal_soft_study_select_1_144_gridpast1',
        35:'risk_all_10_aligned_fair_top_plain_bal_operator_gated_both_unit_4_128_gridpast1',
        37:'risk_all_10_aligned_grouped_32_top_plain_bal_soft_operator_gated_both_unit_4_128_gridpast1',
        40:'risk_all_10_aligned_fair_top_plain_bal_assoc_select_both_center_8_128_gridpast1',
        42:'risk_all_10_aligned_grouped_32_top_plain_bal_soft_assoc_select_both_center_8_128_gridpast1',
        43:'risk_all_10_aligned_fair_top_plain_bal_assoc_select_both_tied_8_128_gridpast1',
        44:'risk_all_10_aligned_grouped_32_top_plain_bal_soft_assoc_select_both_tied_8_128_gridpast1',
        46:'risk_all_10_aligned_fair_top_plain_bal_assoc_select_both_raw_8_128_gridpast1',
        48:'risk_all_10_aligned_grouped_32_top_plain_bal_soft_assoc_select_both_raw_8_128_gridpast1',
        49:'risk_all_10_aligned_fair_top_plain_bal_assoc_select_prev_raw_4_128_gridpast1',
        51:'risk_all_10_aligned_grouped_32_top_plain_bal_soft_assoc_select_prev_raw_4_128_gridpast1',
        56:'risk_all_10_aligned_fair_top_plain_bal_innov_exp_err_0_4_128_gridpast1',
        68:'risk_all_10_aligned_fair_top_plain_bal_contrast_sphere_100_25_exp_event_4_128_gridpast1',
    }
    pool={}
    for name,x in a.items():
        if not ('_fitmem_joint_soft_' in name and '_100_select_both_8_128_' in name and '_bal_' in name):
            continue
        g='grouped_32' in name
        rivals=[name.replace('fitmem_joint_',f'fitmem_{k}_') for k in ['plain','reverse','diag','misaligned']]
        byname={'routing':rivals,'standard':[cfg[i] for i in [2,3,4,9,10,11,12,13,14]],
             'readout':[cfg[i] for i in ([29,37,42,44,48,51] if g else [27,35,40,43,46,49,56,68])]}
        if g:
            h=name.split('_bal_soft_')[-1]
            byname['front']=[RISK+'aligned_fair_top_plain_'+b+'_'+h for b in ['raw','bal','aux']]
        def check(refs):
            assert len(set(refs))==len(refs) and name not in refs
            gap={k:x[k]-min(a[y][k] for y in refs) for k in FIELDS}
            return dict(gap=gap,passed=max(gap.values())<0,refs=refs)
        results={k:check(v) for k,v in byname.items()}
        x.update(candidate=True,pass_real=all(j['passed'] for j in results.values()),
            pass_route=results['routing']['passed'])
        pool[name]=results
    assert len(a)==61 and len(pool)==4
    return dict(main=win([a[k] for k in pool if a[k]['pass_real']]),
                partial=win([a[k] for k in pool if a[k]['pass_route']]),nominees=pool,
                raw_winner=min(a,key=lambda k:a[k]['entire']),
                exploratory=win([v for k,v in a.items() if '_fitmem_joint_' in k]))


def f13(a):
    """Separate the value of residual selection from extra projection work and wider groups."""
    head='assoc_select_both_center_8_128_gridpast1'
    def grouped(g,style,h=head):
        return f'{RISK}aligned_grouped_{g}_{style}_plain_bal_soft_{h}'
    base=[f'{RISK}aligned_fair_top_plain_{b}_{h}' for b in ('raw','aux','bal')
          for h in ('dense','pairedwidth','wider1504',head)]
    rows={}
    for g in (32,88,176):
        name=grouped(g,'mpsub100rescore')
        conditions={
            'control':[grouped(g,k) for k in ('top','mpdirect100rescore','mpadd100rescore','mproll100rescore')],
            'baseline':base,
            'global':[grouped(g,'global')],
            'ref':[k for k in a if k.endswith(('assoc_select_both_raw_8_128_gridpast1','assoc_select_prev_raw_4_128_gridpast1'))]}
        def gap(refs):
            assert refs and name not in refs and len(set(refs))==len(refs)
            d={k:a[name][k]-min(a[r][k] for r in refs) for k in FIELDS}
            return dict(gap=d,refs=refs,passed=max(d.values())<0.)
        rows[name]={k:gap(v) for k,v in conditions.items()}
        a[name].update(candidate=True,pass_real=all(v['passed'] for v in rows[name].values()),
                       pass_route=rows[name]['control']['passed'])
    assert len(a)==69
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
                partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
                raw_winner=min(a,key=lambda k:a[k]['entire']),
                exploratory=win([r for k,r in a.items() if '_mpsub' in k]))


def f14(a):
    """Question-dependent historical selection vs switching a global transformation."""
    fair=RISK+'aligned_fair_top_plain_'
    primary=fair+'bal_'
    group=RISK+'aligned_grouped_32_top_plain_bal_soft_'
    def fronts(head):return [fair+k+'_'+head for k in ['raw','bal','aux']]
    standard=sum([fronts(head) for head in ['dense','pairedwidth','wider1504']],[])
    fixed_heads=['study_select_1_144_gridpast1','operator_gated_both_unit_4_128_gridpast1',
             'assoc_select_both_center_8_128_gridpast1','assoc_select_both_tied_8_128_gridpast1',
             'assoc_select_both_raw_8_128_gridpast1','assoc_select_prev_raw_4_128_gridpast1']
    def check(name,refs):
        assert name not in refs and len(refs)==len(set(refs))
        gap={f:a[name][f]-min(a[x][f] for x in refs) for f in FIELDS}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for pool,read in [('center','soft'),('raw','soft'),('center','sphere')]:
        head=f'recall_select_both_query_{pool}_{read}_4_128_16_gridpast1'
        for pre in [primary,group]:
            name=pre+head
            hypotheses=dict(standard=check(name,standard),
                   memory=check(name,[pre+h for h in fixed_heads]),
                   question=check(name,[name.replace('_query_','_fixed_')]),
                   shared=check(name,[name.replace('_query_','_shared_')]),
                   reader=check(name,[name.replace(f'_{read}_4_', '_flat_4_')]))
            if read=='sphere':
                hypotheses['signed']=check(name,[name.replace('sphere_4_','soft_4_')])
            if pre==group:
                hypotheses['ffn']=check(name,fronts(head))
            rows[name]=hypotheses
            a[name].update(candidate=True,pass_real=all(v['passed'] for v in hypotheses.values()),
                  **{'pass_'+k:v['passed'] for k,v in hypotheses.items()})
    assert len(rows)==6 and len(a)==66
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),nominees=rows,
        raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def f15(a):
    """Is it useful for a router to see low-dimensional previews of the actual experts?"""
    fair=RISK+'aligned_fair_top_plain_'
    standard=[fair+k+'_'+h for h in ['dense','pairedwidth','wider1504'] for k in ['raw','bal','aux']]
    owners=['study_select_1_144_gridpast1','operator_gated_both_unit_4_128_gridpast1',
             'assoc_select_both_center_8_128_gridpast1','assoc_select_both_tied_8_128_gridpast1',
             'assoc_select_both_raw_8_128_gridpast1','contrast_sphere_100_25_exp_event_4_128_gridpast1']
    def check(name,refs):
        assert name not in refs and len(refs)==len(set(refs))
        gap={f:a[name][f]-min(a[x][f] for x in refs) for f in FIELDS}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for bal in ['bal','aux']:
        p=fair+bal+'_'
        for head,k in [('preview_doc_soft_link_8_2_50_center_8_128_gridpast1',8),
                       ('preview_op_signed_link_8_2_50_event_4_128_gridpast1',4)]:
            name=p+head
            controls={m:check(name,[name.replace('_link_',f'_{m}_')]) for m in ['blind','input','roll','norm']}
            dense=name.replace('_8_2_50_',f'_8_{k}_50_')
            tests=dict(standard=check(name,standard),memory=check(name,[p+h for h in owners]),
                       full=check(name,[dense.replace('_link_','_blind_')]),**controls)
            rows[name]=tests
            a[name].update(candidate=True,pass_real=all(v['passed'] for v in tests.values()),
                 pass_route=all(c['passed'] for c in controls.values()),
                 **{'pass_'+k:v['passed'] for k,v in tests.items()})
    assert len(rows)==4 and len(a)==67
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
        partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
        raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def f16(a):
    """Learned coefficient dictionary on the readout of shared document state."""
    fair=RISK+'aligned_fair_top_plain_'
    standard=[fair+k+'_'+h for h in ['dense','pairedwidth','wider1504'] for k in ['raw','bal','aux']]
    def check(name,refs):
        assert name not in refs and len(refs)==len(set(refs))
        gap={f:a[name][f]-min(a[x][f] for x in refs) for f in FIELDS}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for bal in ['bal','aux']:
        p=fair+bal+'_'
        fixed=[p+h for h in ['operator_gated_both_unit_4_128_gridpast1','study_select_1_144_gridpast1',
                             'assoc_select_both_center_8_128_gridpast1']]
        for content in ['event','err']:
            owner='contrast_sphere_100_25_exp_'+content+'_4_128_gridpast1'
            name=p+'book_learn_32_4_50_8_'+owner
            refs=[p+owner,p+owner.replace('sphere_100','sphere_150'),p+owner.replace('sphere_100','sphere_200'),
                  p+owner.replace('sphere_100','linear_100'),p+'innov_exp_'+content+'_0_4_128_gridpast1']
            tests=dict(standard=check(name,standard),memory=check(name,fixed),
                    base=check(name,refs),learn=check(name,[name.replace('book_learn_','book_fixed_')]),
                    correspondence=check(name,[name.replace('book_learn_','book_shuffled_')]),
                    nonlinear=check(name,[name.replace('learn_32_4','linear_32_0')]),
                    sparse=check(name,[name.replace('learn_32_4','learn_32_0')]))
            rows[name]=tests
            a[name].update(candidate=True,pass_real=all(v['passed'] for v in tests.values()),
                 pass_route=all(tests[m]['passed'] for m in ['base','learn','correspondence','nonlinear','sparse']),
                 **{'pass_'+k:v['passed'] for k,v in tests.items()})
    assert len(rows)==4
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
        partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
        raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def f17(a):
    """Is a learned probability allocation gate useful beyond a scalar calibration or stronger memory?"""
    fair=RISK+'aligned_fair_top_plain_'
    standard=[fair+k+'_'+h for h in ['dense','pairedwidth','wider1504'] for k in ['raw','bal','aux']]
    primary='assoc_select_both_center_8_128_gridpast1'
    controls=['assoc_select_both_tied_8_128_gridpast1','study_select_1_144_gridpast1',
              'operator_gated_both_unit_4_128_gridpast1']
    def check(name,refs,fields=FIELDS):
        assert name not in refs and len(refs)==len(set(refs))
        gap={f:a[name][f]-min(a[x][f] for x in refs) for f in fields}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for bal in ['bal','aux']:
        p=fair+bal+'_'
        def mass(k,h):return p+'allocation_'+k+'_100_'+h
        for mode in ['learn','stats']:
            name=mass(mode,primary)
            gates=[mass(m,primary) for m in ['bias','hidden','hold']]
            strong=[mass(m,'pairedwidth') for m in ['stats','bias','hidden']]
            # A uniform shift of all fresh candidates cannot directly alter their conditional ranking.
            fields=[f for f in FIELDS if f!='choice']
            tests=dict(standard=check(name,standard),
                  controlled=check(name,strong),memory=check(name,[mass(mode,h) for h in controls]),
                  owner=check(name,[p+primary],fields),gate=check(name,gates,fields))
            if mode=='learn':
                tests['half']=check(name,[p+'allocation_hold_50_'+primary],fields)
            rows[name]=tests
            a[name].update(candidate=True,pass_real=all(v['passed'] for v in tests.values()),
                 pass_route=all(tests[m]['passed'] for m in ['owner','gate']+(['half'] if mode=='learn' else [])),
                 **{'pass_'+k:v['passed'] for k,v in tests.items()})
    assert len(rows)==4 and len(a)==61
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
        partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
        raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def f18(a):
    """One set of operators reading two different prefix statistics."""
    fair=RISK+'aligned_fair_top_plain_'
    standard=[fair+k+'_'+h for h in ['dense','pairedwidth','wider1504'] for k in ['raw','bal','aux']]
    refs=['study_select_1_144_gridpast1','operator_gated_both_unit_4_128_gridpast1',
          'assoc_select_both_center_8_128_gridpast1','assoc_select_both_tied_8_128_gridpast1',
          'assoc_select_both_raw_8_128_gridpast1','innov_lift_adaptive_0_4_128_gridpast1',
          'contrast_sphere_100_25_exp_event_4_128_gridpast1']
    def check(name,arms):
        assert name not in arms and len(arms)==len(set(arms))
        gap={f:a[name][f]-min(a[x][f] for x in arms) for f in FIELDS}
        return dict(refs=arms,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for b in ('bal','aux'):
        p=fair+b+'_'
        for head in ('sphere_100_25_exp_event','temp_100_25_lift_adaptive'):
            key=p+'combined_center_dynamic_50_query_contrast_'+head+'_4_128_gridpast1'
            tests=dict(standard=check(key,standard),memory=check(key,[p+h for h in refs]),
                query=check(key,[key.replace('_query_', '_uniform_')]),
                independent=check(key,[key.replace('_center_', '_'+m+'_') for m in ['tied','none']]),
                mix=check(key,[key.replace('_dynamic_', '_'+m+'_') for m in ['global','fixed']]),
                both=check(key,[key.replace('_dynamic_', '_'+m+'_') for m in ['contextonly','eventonly']]))
            rows[key]=tests
            a[key].update(candidate=True,pass_real=all(v['passed'] for v in tests.values()),
                          pass_route=tests['query']['passed'] and tests['independent']['passed'],
                          **{'pass_'+k:v['passed'] for k,v in tests.items()})
    assert len(rows)==4 and len(a)==71
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
        partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
        raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def f19(a):
    """Can the score for a direct repetition be routed independently of semantic credit?"""
    fair=RISK+'aligned_fair_top_plain_'
    standard=[fair+k+'_'+h for h in ['dense','pairedwidth','wider1504'] for k in ['raw','bal','aux']]
    root='assoc_select_both_center_8_128_gridpast1'
    controls=['assoc_select_both_tied_8_128_gridpast1','study_select_1_144_gridpast1',
              'assoc_select_both_raw_8_128_gridpast1']
    def check(name,refs,fields=FIELDS):
        assert name not in refs and len(refs)==len(set(refs))
        gap={f:a[name][f]-min(a[x][f] for x in refs) for f in fields}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    direct=[f for f in FIELDS if f!='choice']
    for b in ('bal','aux'):
        p=fair+b+'_'
        def control(m,h=root):return p+'discount_'+m+'_25_'+h
        name=control('both')
        tests=dict(standard=check(name,standard),
            owner=check(name,[p+root],direct),
            memory=check(name,[control('both',r) for r in controls]),
            competition=check(name,[p+h for h in controls+['operator_gated_both_unit_4_128_gridpast1']]),
            learned=check(name,[control(k) for k in ['reader','writer','scalar','fixed']],direct),
            content=check(name,[control('plain'),control('shifted')],direct),
            allocate=check(name,[p+'allocation_'+k+'_100_'+root for k in ('learn','stats')],direct))
        rows[name]=tests
        a[name].update(candidate=True,pass_real=all(v['passed'] for v in tests.values()),
            pass_route=all(tests[m]['passed'] for m in ('owner','learned','content')),
            **{'pass_'+k:v['passed'] for k,v in tests.items()})
    assert len(rows)==2 and len(a)==74
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
        partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
        raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))


def f20(a):
    """Does sparse per-coordinate credit survive a same-V, same-budget alignment control?"""
    base=RISK+'aligned_fair_top_plain_'
    standard=[base+b+'_'+n for b in ('raw','bal','aux') for n in ('dense','pairedwidth','wider1504')]
    def check(i,refs):
        assert i not in refs and len(refs)==len(set(refs))
        gap={f:a[i][f]-min(a[z][f] for z in refs) for f in FIELDS}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for b in ('bal','aux'):
        start=base+b+'_'
        def head(mode='aligned',active=32):
            return start+f'predictive_{mode}_energy_352_{active}_select_128_gridpast1'
        key=head()
        strong=[start+f+'_gridpast1' for f in ('assoc_select_both_center_8_128',
                  'assoc_select_both_tied_8_128','assoc_select_both_raw_8_128',
                  'study_select_1_144','operator_gated_both_unit_4_128',
                  'feature_gatep_both_top32_256_128','feature_gated_both_signed_256_128')]
        tests=dict(standard=check(key,standard),memory=check(key,strong),
                  owner=check(key,[start+'study_select_1_128_gridpast1']),
                  gradient=check(key,[head(m) for m in ('roll','shuffle','current','lag2')]),
                  context=check(key,[head('flat'),head('uniform')]),
                  sparse=check(key,[head(active=0)]),learned=check(key,[head('fixed')]))
        rows[key]=tests
        a[key].update(candidate=True,pass_real=all(v['passed'] for v in tests.values()),
                pass_route=all(tests[k]['passed'] for k in ('owner','gradient','context')),
                **{'pass_'+k:v['passed'] for k,v in tests.items()})
    assert len(rows)==2 and len(a)==72
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
        partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
        raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))


def f21(a):
    """Provisional pass: actual previous-token utility versus swapping or omitting credit."""
    base=RISK+'aligned_fair_top_plain_'
    standard=[base+b+'_'+h for h in ['dense','pairedwidth','wider1048','wider1504','wider1800']
              for b in ('raw','bal','aux')]
    def check(i,refs):
        assert i not in refs and len(refs)==len(set(refs))
        gap={f:a[i][f]-min(a[z][f] for z in refs) for f in FIELDS}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for balance in ('bal','aux'):
        start=base+balance+'_'
        old=start+'assoc_select_both_center_8_128_gridpast1'
        def head(mode='gain',src='post'):
            return start+f'credit_{src}_{mode}_25_assoc_select_both_center_8_128_gridpast1'
        key=head()
        strong=[start+h+'_gridpast1' for h in ('assoc_select_both_tied_8_128',
                 'assoc_select_both_raw_8_128','operator_gated_both_unit_4_128','study_select_1_144')]
        tests=dict(standard=check(key,standard),memory=check(key,strong),
                   owner=check(key,[old]),identity=check(key,[head('roll'),head('oppose')]),
                   history=check(key,[head('share')]),
                   posterior=check(key,[head(src=s) for s in ('prior','unscaled','observed')]))
        rows[key]=tests
        a[key].update(candidate=True,pass_real=all(s['passed'] for s in tests.values()),
                     pass_route=all(tests[k]['passed'] for k in ('owner','identity','history')),
                     **{'pass_'+k:v['passed'] for k,v in tests.items()})
    assert len(rows)==2 and len(a)==71
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
           partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
           raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def f22(a):
    """Local evidence per channel with the same query and value matrices."""
    base=RISK+'aligned_fair_top_plain_'
    standard=[base+b+'_'+h for h in ['dense','pairedwidth','wider1504'] for b in ('raw','bal','aux')]
    def check(i,refs):
        assert i not in refs and len(refs)==len(set(refs))
        gap={f:a[i][f]-min(a[z][f] for z in refs) for f in FIELDS}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for balance in ('bal','aux'):
        start=base+balance+'_'
        old=start+'assoc_select_both_center_8_128_gridpast1'
        def head(mode='joint',active=0):
            return start+f'channel_{mode}_8_100_{active}_assoc_select_both_center_8_128_gridpast1'
        strong=[start+h+'_gridpast1' for h in ('assoc_select_both_tied_8_128',
                 'assoc_select_both_raw_8_128','operator_gated_both_unit_4_128','study_select_1_144')]
        for active in [0,2]:
            key=head('joint',active)
            tests=dict(standard=check(key,standard),memory=check(key,strong),
                       owner=check(key,[old,head('base')]),
                       identity=check(key,[head('mean',active),head('position',active)]),
                       hierarchy=check(key,[head('local')]))
            if active:tests['sparse']=check(key,[head('joint')])
            rows[key]=tests
            a[key].update(candidate=True,pass_real=all(s['passed'] for s in tests.values()),
                        pass_route=all(tests[k]['passed'] for k in ('owner','identity')),
                        **{'pass_'+k:v['passed'] for k,v in tests.items()})
    assert len(rows)==4 and len(a)==70
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
           partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
           raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def f23(a):
    """Separate the event and the history before one common vocabulary projection."""
    base=RISK+'aligned_fair_top_plain_'
    standard=[base+b+'_'+h for h in ['dense','pairedwidth','wider1504','wider1552'] for b in ('raw','bal','aux')]
    def check(i,refs):
        assert i not in refs and len(refs)==len(set(refs))
        gap={f:a[i][f]-min(a[z][f] for z in refs) for f in FIELDS}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for balance in ('bal','aux'):
        start=base+balance+'_'
        ev='contrast_sphere_100_25_exp_event_4_128_gridpast1'
        def key(k='add',s='full',t=10):
            return start+f'parallelmem_{k}_{s}_dynamic_{t}_8_'+ev
        old=[start+h+'_gridpast1' for h in ('assoc_select_both_center_8_128',
                          'assoc_select_both_tied_8_128','study_select_1_144')]
        only=[start+ev,key('event'),key('context','full',90)]
        early=[start+'combined_center_dynamic_50_query_'+ev,key('add','compete',50)]
        for kind in ['add','protect','split']:
            k=key(kind)
            tests=dict(standard=check(k,standard),memory=check(k,old),separate=check(k,only),
                       order=check(k,early),identity=check(k,[key(kind,'direct'),key(kind,'uniform')]))
            rows[k]=tests
            a[k].update(candidate=True,pass_real=all(s['passed'] for s in tests.values()),
                        pass_route=all(tests[l]['passed'] for l in ('separate','identity')),
                        **{'pass_'+l:v['passed'] for l,v in tests.items()})
    assert len(rows)==6 and len(a)==72
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
           partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
           raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def f24(a):
    """Can the previous reading predict a useful assignment of the innovation?"""
    base=RISK+'aligned_fair_top_plain_'
    standard=[base+b+'_'+h for h in ['dense','pairedwidth','wider1504'] for b in ('raw','bal','aux')]
    def check(i,refs):
        assert i not in refs and len(refs)==len(set(refs))
        gap={f:a[i][f]-min(a[z][f] for z in refs) for f in FIELDS}
        return dict(refs=refs,gap=gap,passed=max(gap.values())<0.)
    rows={}
    for balance in ('bal','aux'):
        start=base+balance+'_'
        center='assoc_select_both_center_8_128_gridpast1'
        def key(rule,mode='signed',src='err'):
            size=128 if mode=='direct' else 256
            return start+f'evidence_{rule}_{mode}_{src}_{size}_32_100_100_'+center
        strong=[start+h+'_gridpast1' for h in ('assoc_select_both_tied_8_128','assoc_select_both_raw_8_128',
                                                'operator_gated_both_unit_4_128','study_select_1_144')]
        for rule in ('posterior','residual'):
            i=key(rule)
            tests=dict(standard=check(i,standard),memory=check(i,strong),original=check(i,[start+center,key('parent')]),
                       combine=check(i,[key('prior'),key('only')]),error=check(i,[key(rule,'signed','obs')]),
                       features=check(i,[key(rule,'dense'),key(rule,'direct'),key(rule,'fixed')]))
            if rule=='residual':tests['subtract']=check(i,[key('posterior')])
            rows[i]=tests
            a[i].update(candidate=True,pass_real=all(s['passed'] for s in tests.values()),
                       pass_route=all(tests[l]['passed'] for l in ('original','combine','error')),
                       **{'pass_'+l:v['passed'] for l,v in tests.items()})
    assert len(rows)==4 and len(a)==75
    return dict(main=win([a[k] for k in rows if a[k]['pass_real']]),
                partial=win([a[k] for k in rows if a[k]['pass_route']]),nominees=rows,
                raw_winner=min(a,key=lambda x:a[x]['entire']),strongest_base=min(standard,key=lambda x:a[x]['entire']))

def decide(stage):
    d=ROOT/(stage+'_decision')
    a=get(stage)
    info={'r13':r13,'r13b':r13,'f2':f2,'r15':r15,'f4':f4,'f5':f5,'f5b':f5,'f6':f6,'f7':f7,'f8':f8,'f9':f9,'f10':f10,'f11':f11,'f12':f12,'f13':f13,'f14':f14,'f15':f15,'f16':f16,'f17':f17,'f17b':f17,'f18':f18,'f19':f19,'f20':f20,'f21':f21,'f22':f22,'f23':f23,'f24':f24}[stage](a)
    d.mkdir()
    shutil.copy(HERE/'decide.py',d/'decide.py')
    save(d/'selection.json',info)
    dump(d/'scores.csv',sorted(a.values(),key=lambda x:x['entire']))
    seal(d,dict(stage=stage,seal_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                input=sha(ROOT/'remote'/stage/'results/dev_choice/manifest.json')))
    print(info)
if __name__=='__main__':decide(sys.argv[1])

