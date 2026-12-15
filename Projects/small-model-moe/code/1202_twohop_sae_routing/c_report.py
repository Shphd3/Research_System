"""Aggregate paired seed × combination draws, numerical routing audits, curves and literal cases."""
import collections
import csv
import json
import textwrap
import numpy as np
from c_common import ROOT,OUT,SEEDS,ARMS,folder,json_rows
from c_experts import locked_method

def csvwrite(name,rows):
    if not rows:return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,cols);w.writeheader();w.writerows(rows)


def boot(x,group):
    """Paired seed and grouping unit, redraw each on every replicate."""
    x=np.asarray(x,float)
    distinct=np.unique(group)
    x=np.stack([x[:,group==u].mean(1) for u in distinct],1)
    rng=np.random.default_rng(120214)
    a=rng.integers(0,x.shape[0],(1000,x.shape[0]))
    b=rng.integers(0,x.shape[1],(1000,x.shape[1]))
    d=x[a[:,:,None],b[:,None,:]].mean((1,2))
    return float(x.mean()),float(np.quantile(d,.025)),float(np.quantile(d,.975))


def fmt(x):
    return '%.2f [%.2f, %.2f]' % tuple(100*v for v in x)


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from c_common import atomic
    select=[];end=[];loads=[];quality=[];curves=[];snips=[];reports={}
    trip_group=np.repeat(np.arange(16),4*21)  # 21 unique stratified triplets per combination & answer at test.
    rows=json_rows('test')
    transfer=OUT/'natural_transfer'
    c3=json.loads((transfer/'transfer.json').read_text()) if (transfer/'transfer.json').exists() else None
    for panel in ('endpoint','full'):
        if not all((folder(panel,s)/'prepare.json').exists() for s in SEEDS):continue
        selected,scores=locked_method(panel)
        selectp={}
        for method in ('c1','c2'):
            dd=[]
            for s in SEEDS:
                dd.append(np.load(folder(panel,s)/'routes.npz')['test_'+method+'_triplet_delta'])
                ab=json.loads((folder(panel,s)/'prepare.json').read_text())
                for template in ('test','test_paraphrase'):
                    hk='test_'+method+('_paraphrase' if template.endswith('paraphrase') else '')
                    item=ab['loads'][hk]
                    loads.append(dict(panel=panel,seed=s,method=method,template=template,**{f'cluster{k}':v for k,v in enumerate(item['loads'])},entropy_bits=item['entropy_bits']))
                if method=='c1':
                    for name,val in ab['quality'].items():quality.append(dict(panel=panel,seed=s,subset=name,**val))
            assert np.shape(dd)[1]==len(trip_group)
            effect=boot(dd,trip_group);selectp[method]=effect
            select.append(dict(panel=panel,method=method,validation_gap=scores[method],selected=(method==selected),mean=effect[0],lo=effect[1],hi=effect[2]))
        deployed=selected
        if c3:
            scores['c3']=float(np.mean([c3[f'val_{s}']['mean'] for s in SEEDS]))
            deployed=max(scores,key=scores.get)
            with np.load(transfer/'routes.npz') as transfer_data:
                eff=boot(np.asarray([transfer_data[f'test_delta_{s}'] for s in SEEDS]),trip_group)
            selectp['c3']=eff
            for block in select:
                if block['panel']==panel:block['selected']=block['method']==deployed
            select.append(dict(panel=panel,method='c3',validation_gap=scores['c3'],selected='c3'==deployed,mean=eff[0],lo=eff[1],hi=eff[2]))
        if not all((folder(panel,s)/arm/'result.json').exists() for s in SEEDS for arm in ARMS):
            reports[panel]=dict(selected=selected,selectivity=selectp);continue
        ok={}
        extra=tuple(k for k in ('gate_random','c3','c3_random') if all((folder(panel,s)/k/'result.json').exists() for s in SEEDS))
        these=ARMS+extra
        for arm in these:
            accuracy=[]
            for seed in SEEDS:
                path=folder(panel,seed)/arm
                p=np.load(path/'test_fp32.npz')
                if not np.array_equal(p['base_id'],np.arange(len(rows))):raise ValueError('Base IDs changed')
                if arm=='sae':gold=p['labels'];combo=p['combo'];freq=p['freq']
                else:assert np.array_equal(gold,p['labels'])
                accuracy.append((p['selected']==gold).astype(float))
                for rec in json.loads((path/'curve.json').read_text()):
                    curves.append(dict(panel=panel,seed=seed,method=arm,step=rec['step'],prediction_tokens=rec['prediction_tokens'],prefix_tokens=rec['prefix_tokens'],rare=rec['rare'],all=rec['acc']))
            ok[arm]=np.array(accuracy)
        block={}
        for arm in these:
            for subset,mask in [('rare',freq==1),('all',np.ones(len(freq),bool))]:
                value=boot(ok[arm][:,mask],combo[mask])
                match={'gate8':'gate_random','gate_random':'gate_random','c3':'c3_random','c3_random':'c3_random'}.get(arm,'random')
                if match not in ok:match='random'
                diff=boot((ok[arm]-ok[match])[:,mask],combo[mask])
                end.append(dict(panel=panel,method=arm,control=match,subset=subset,n_items=int(mask.sum()),n_seeds=3,
                     mean=value[0],lo=value[1],hi=value[2],minus_random=diff[0],difference_lo=diff[1],difference_hi=diff[2]))
                if subset=='rare':block[arm]={'accuracy':value,'difference':diff}
        # Cases with disagreement or agreement, predeclared order. Each input remains literal.
        rng=np.random.default_rng(120291)
        for a,b in [('sae','random'),('gate8','sae'),('oracle','gate8')]:
            mask=(freq==1)&(ok[a][0]>ok[b][0])
            if not mask.any():continue
            ix=int(rng.choice(np.flatnonzero(mask)));r=rows[ix]
            if panel=='endpoint':
                actual=r['prompt'][:-2]+f" end {r['gold']['end']} ="
            else:
                upred=int(np.load(ROOT/'A'/'explicit_17'/'test_predictions.npz')['u_pred'][ix])
                actual=r['prompt']+f' u ={upred} z ='
            rec=dict(panel=panel,id=r['id'],prompt=actual,answer=r['answer'],chain=[r['gold']['start'],r['gold']['middle'],r['gold']['end']],shown_endpoint=panel=='endpoint',seed=17)
            for arm in these:
                p=np.load(folder(panel,17)/arm/'test_fp32.npz')
                score=p['candidate_logits'][ix].astype(float);prob=np.exp(score-score.max());prob=prob/prob.sum()
                rec[arm]=dict(answer='LMNP'[int(score.argmax())],gold_probability=float(prob[np.flatnonzero(p['choices']==p['labels'][ix])[0]]),route=int(p['route'][ix]))
            snips.append(rec)
        reports[panel]=dict(selected=selected,deployable_selected=deployed,validation_selectivity=scores,selectivity=selectp,rare=block)
    csvwrite('heldout_selectivity',select);csvwrite('heldout_route_effects',end);csvwrite('cluster_loads',loads)
    csvwrite('dictionary_quality',quality);csvwrite('training_curves',curves)
    (OUT/'expert_cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in snips))
    if not reports:return
    atomic(OUT/'decision.json',reports)
    # Plot honest missing labels for panels whose required gate or training is incomplete.
    panels=list(reports);fig,ax=plt.subplots(1,1+len(panels),figsize=(5+4*len(panels),3.25),layout='constrained')
    ax=np.atleast_1d(ax);cols={'endpoint':'#346c86','full':'#bb6837'}
    for i,p in enumerate(panels):
        stats=reports[p]['selectivity']
        for j,m in enumerate(('c1','c2','c3') if c3 else ('c1','c2')):
            v,lo,hi=np.array(stats[m])*100
            ax[0].errorbar(j+.13*(i-(len(panels)-1)/2),v,yerr=[[v-lo],[hi-v]],fmt='o',capsize=4,
                         color=cols[p],label=p.capitalize() if j==0 else None)
    ax[0].set_xticks(range(3 if c3 else 2),(['C1 · warm','C2 · filtered','C3 · transfer'] if c3 else ['C1 · warm','C2 · filtered']));ax[0].axhline(0,color='.5',lw=.85);ax[0].legend(frameon=False)
    ax[0].set_ylabel('Same-rule co-clustering advantage (pp)');ax[0].set_title('Held-out rule selectivity')
    colors={'sae':'#286b85','gate8':'#d08236','random':'#979797','oracle':'#677c3a','gate_random':'#bb9c91','c3':'#7966a3','c3_random':'#b7a9c2'}
    for axis,p in zip(ax[1:],panels):
        for m in colors:
            rr=[r for r in curves if r['panel']==p and r['method']==m]
            if not rr:continue
            steps=sorted({r['prediction_tokens'] for r in rr})
            yy=[np.mean([r['rare'] for r in rr if r['prediction_tokens']==k])*100 for k in steps]
            axis.plot(steps,yy,marker='o',ms=3,linewidth=1.6,color=colors[m],label=m.upper() if m=='sae' else m)
        axis.axhline(25,c='.6',ls=':',lw=.9);axis.set_ylim(0,102);axis.set_ylabel('Rare validation accuracy (%)')
        axis.set_xlabel('Supervised prediction tokens');axis.set_title('Endpoint shown' if p=='endpoint' else 'Two-hop retrieval')
        if axis.lines and any(r['panel']==p for r in curves):axis.legend(frameon=False,ncol=2,fontsize=8)
    for axis in ax:
        axis.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'fig4_sae_routing.png',dpi=300);fig.savefig(ROOT/'fig4_sae_routing.pdf');plt.close(fig)
    lines=['# Track C　路由与簇实例','',
           '每个种子先做 150 次无族号的共享热身。路由器只读取给出终点前的查询位置，重新计算去掉第一个来源词元注意力后的 L13 后支写回，并扣除各模板的训练集均值。C1 保留新 SAE 的所有坐标，C2 用 1,024 条训练区无标签扰动筛坐标。字典和簇中心固定。端到端门控有 8 维隐藏层，四组均使用同容量的四个 Q/V 专家。C1/C2 的两种措辞均在字典拟合时出现过，测试题的表内容和三元组独立留出。表中测试的 95% 区间来自 1,000 次配对抽样，重抽种子和有序表组合。','']
    for panel,sec in reports.items():
        lines+=['## '+('给定终点，隐去族号' if panel=='endpoint' else 'A1 通过后的完整检索'),'',
                f"验证集选出 {sec['selected'].upper()}。在 1,344 组跨模板三元组上，C1 与 C2 的同族减近词面异族同簇率分别为 {fmt(sec['selectivity']['c1'])} 和 {fmt(sec['selectivity']['c2'])} 个百分点。",'']
        if 'rare' in sec:
            if 'c3' in sec['selectivity']:
                lines += [f"原前缀经冻结 2B 官方 L12 SAE，从最后一行表末至查询末取特征跳变，投到自然步骤簇；这需要另一次 2B 前向。三方案在开发集研判胜出者为 {sec['deployable_selected'].upper()}，C3 在相同留出三元组上的选择性为 {fmt(sec['selectivity']['c3'])} 个百分点。",'']
            lines+=['| 路由 | 稀有题准确率及 95% CI（%） | 相对负载匹配随机的差值及 95% CI（百分点） |','|---|---:|---:|']
            for k,v in sec['rare'].items():lines += [f"| {k} | {fmt(v['accuracy'])} | {fmt(v['difference'])} |"]
        lines+=['','### 四簇逐字抽样','']
        ex=[json.loads(x) for x in (folder(panel,17)/'cluster_examples.jsonl').open()]
        for method in ('c1','c2'):
            for cl in range(4):
                group=[r for r in ex if r['method']==method and r['cluster']==cl]
                lines+=['#### '+method.upper()+' 簇 '+str(cl)+'','']
                if not group:lines+=['该簇在测试集无样本。','']
                for r in group:lines += [f"{r['id']}　{r['template']}　族 {r['family']}　金标 {r['answer']}",'','```text',r['prompt'],'```','']
    natural=OUT/'natural'/'c3_audit.json'
    if natural.exists():
        lookup=json.loads(natural.read_text());lines+=['## 跨语料差分','',f"底层样本数 {lookup['cases']}。差分包含反事实输入，部署时仅提供原样本，C3 的中心用于离线功能核验。",'']
        for r in lookup['results']:
            if r['kind']=='cross_corpus':lines+=[f"L{r['layer']} seed {r['seed']}，跨语料可匹配 {r['n']} 个锚点"+(f"，同为改答案/保答案相对异类的同簇差 {100*r['mean']:.1f} 个百分点。" if r['n'] else '。')]
        for line in (OUT/'natural'/'examples.jsonl').read_text().splitlines():
            ex=json.loads(line)
            if ex['seed']!=17 or ex['layer']!=12:continue
            lines+=['',f"簇 {ex['cluster']}　{ex['id']}　{ex['operation']}",'','```text',ex['orig'],'```','']
    nat_csv=[];nat_loads=[]
    for sub,description in [('','天气与自然题的答案是否随编辑翻转'),('step_edges','数学、代码、科学轨迹中定义量复用与中间式复用')]:
        path=OUT/'natural'/sub/'c3_audit.json'
        if not path.is_file():continue
        dd=json.loads(path.read_text())
        nat_csv.extend([dict(panel=sub or 'edits',**r) for r in dd.get('paired_summary',[])])
        for r in dd.get('results',[]):
            if r['kind']=='load':
                nat_loads.append(dict(panel=sub or 'edits',seed=r['seed'],layer=r['layer'],subset=r['subset'],entropy_bits=r['entropy_bits'],**{f'cluster{k}':n for k,n in enumerate(r['loads'])}))
        lines+=['',f'### {description}','',f"独立故事数 {dd['cases']}。下列区间同时重抽题族和三组种子，共 1,000 次；同一三元组保留正负配对。",'']
        for row in dd.get('paired_summary',[]):
            if row['across']:
                lines += [f"L{row['layer']}，跨域同类减异类的同簇率为 {fmt([row['paired_gap'],row['lo'],row['hi']])} 个百分点。仅以差分范数聚类时为 {fmt([row['scalar_gap'],row['scalar_lo'],row['scalar_hi']])} 个百分点，方向聚类超过范数对照的差为 {fmt([row['above_norm'],row['above_norm_lo'],row['above_norm_hi']])} 个百分点。"]
        if sub:
            for r in [json.loads(x) for x in (path.parent/'examples.jsonl').open()]:
                if r['seed']==17 and r['layer']==12:
                    lines += ['',f"簇 {r['cluster']}　{r['id']}　{r['operation']}",'',r['orig'],'',r['edited']]
    if c3:
        lines+=['','## C3 自然步骤中心在合成原前缀上的分配','']
        exemplars=[json.loads(x) for x in (transfer/'examples.jsonl').open()]
        for k in range(4):
            matching=[r for r in exemplars if r['cluster']==k]
            lines += [f'### 簇 {k}','']
            if not matching:lines+=['本簇在这些测试前缀上为空。','']
            for r in matching:lines+=[r['id']+'　'+r['template'],'','```text',r['prompt'],'```','']
    csvwrite('natural_selectivity',nat_csv);csvwrite('natural_loads',nat_loads)
    novel=[]
    for panel in panels:
        if all((folder(panel,s)/'novel_template.npz').exists() for s in SEEDS):
            for m in ('c1','c2'):
                mat=np.stack([np.load(folder(panel,s)/'novel_template.npz')[m+'_delta'] for s in SEEDS])
                v,lo,hi=boot(mat,trip_group)
                novel.append(dict(panel=panel,method=m,mean=v,lo=lo,hi=hi))
    csvwrite('previously_unseen_template',novel)
    if novel:
        lines+=['','## 未参与字典拟合的第三种措辞','',
          '前两种模板的去均值参数来自训练表实例。第三种格式保留同样四张表并改写查询；这次固定沿用原模板均值。','']
        for r in novel:lines+=[f"{r['panel']} {r['method'].upper()}，选择性 {fmt([r['mean'],r['lo'],r['hi']])} 个百分点。"]
    (OUT/'cases_c_cn.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':run()
