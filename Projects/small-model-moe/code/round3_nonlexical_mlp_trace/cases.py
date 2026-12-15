from analysis import *
def render():
    df=frame('case_metrics');layer=frame('layer_trajectories');panels={s:{c['id']:c for c in content(OUT/(s+'_panel.jsonl'))} for s in ('proof','natural')}
    cert={r['id']:r for r in content(OUT/'proof_certificates.jsonl')}
    selected=[];families=set()
    for src,m,mode,wrong,order,asc in [
        ('proof','qwen06','B',True,'rescue_gain',False),('proof','qwen35','A',True,'sensitivity',False),
        ('proof','qwen06','A',True,'sensitivity',True),('proof','qwen35','B',True,'rescue_gain',True),
        ('proof','qwen06','B',False,'sensitivity',False),('natural','qwen35','OT',True,'layer_recovery',False),
        ('natural','qwen06','OT',True,'sensitivity',True),('natural','qwen35','OT',True,'rescue_gain',False),
        ('natural','qwen35','OT',True,'rescue_gain',True)]:
        z=df[(df.corpus==src)&(df.model==m)&(df['mode']==mode)&(df.actual_wrong==wrong)&~df.family.isin(families)].sort_values(order,ascending=asc)
        if src=='natural' and m=='qwen35' and order=='rescue_gain' and not asc:
            z=z[(z.rescue_flip==1)&(z.sham_flip==0)]
            preferred=z[z.id=='OT-0675a0674c24:1']
            if len(preferred):z=preferred
        if len(z):
            v=z.iloc[0];selected.append(v);families.add(v.family)
    book=['# Round 3 原文案例','每例的概率均为原金标在两个候选中的归一化概率。翻转前提后仍跟踪同一个答案。层号从 0 起算。']
    for i,v in enumerate(selected,1):
        c=panels[v.corpus][v.id]
        hist=layer[(layer.id==v.id)&(layer.model==v.model)].sort_values('layer')
        up=hist.loc[hist.lens_change.idxmax()];down=hist.loc[hist.lens_change.idxmin()]
        ff={x['id']:x for x in content(OUT/f'{v.corpus}_{v.model}_follow.jsonl')}[v.id]
        x,y=ff['jobs']['new'];ab=c['audit'][v.model]
        gold,foil=[c['options'][k].strip() for k in (c['gold'],1-c['gold'])]
        book+=['',f"## {i}. {v.corpus} · {v.model} · {v.id}",'',f"原金标 **{gold}**，另一候选 **{foil}**。决策 token ID 依候选原序为 {ab['answer_ids']}，真／无关编辑距决策位置 {ab['distance'][0]}／{ab['distance'][1]} token。"]
        if v.corpus=='proof':
            book+=['','原版、翻转版和无关版的全部改动分别为','','~~~text',*[c[k].splitlines()[0] for k in ('orig','flip_premise','irrelevant_ctrl')],'~~~','','原理论金标推导实际使用的规则','','~~~text',*cert[v.id]['source_rule_text'],'~~~','','目标原文','','> '+c['query'].replace('\n',' ')]
        else:
            book+=['',f"原题来自 {c['source_name']}，本地分片第 {c['source_row']} 行（从 0 起算）。",'','> '+c['source_text'].split('\n\n')[0].replace('\n',' ')[:420],'','原推理截断片段','','> '+c['source_reasoning'].replace('\n',' '),'','三个已发布的测试实例及答案','','~~~text']
            for label,key,out in zip(('orig','flip','control'),('instance','flip_instance','ctrl_instance'),c['oracle']):book+=[label+'  →  '+out,c[key]]
            book+=['~~~','','目标原文','','> '+c['query']]
        book+=['',f"原题 P({gold}) = {expit(v.orig):.4f}，翻转后 {expit(v.flip):.4f}，无关修改后 {expit(v.control):.4f}。全题翻转改变 {v.full_effect:+.3f} nat，联合替换新 8 头后原题概率为 {expit(x):.4f}。",'',f"原题残差读出的最大上升出现在 L{int(up.layer)}（{up.lens_before:+.2f} → {up.lens_orig:+.2f} nat），最大下降在 L{int(down.layer)}（{down.lens_before:+.2f} → {down.lens_orig:+.2f} nat）。该下降层的固定归一化直接写入为 token mixer {down.attn_orig:+.2f}、MLP {down.mlp_orig:+.2f} nat。"]
        if pd.notna(v.rescue_margin):
            book+=['',f"留族定向补丁为 L{int(v.layer)} {v.module}，正参照 {v.donor}。干预将 P({gold}) 从 {expit(v.orig):.4f} 推至 **{expit(v.rescue_margin):.4f}**，等能量随机方向得到 {expit(v.sham_margin):.4f}。{'定向干预救回答案。' if v.rescue_margin>0 else '定向干预后两项打平。' if v.rescue_margin==0 else '定向干预后仍选干扰项。'}"]
        else:book+=['','该例是正参照，上述联合补丁给出了前提传递的干预前后概率。']
    (OUT/'round3_casebook.md').write_text('\n'.join(book)+'\n')
    return selected
if __name__=='__main__':render()
