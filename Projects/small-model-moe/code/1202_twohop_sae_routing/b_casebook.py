"""Generate the Chinese appendix directly from measured texts, margins and token offsets."""
from b_panels import B,read
import numpy as np,pandas as pd,json
FENCE=chr(96)*3
def sigmoid(x):return 1/(1+np.exp(-x))
def main():
    text=['## Track B　天气、自然反事实与 SAE 特征序列','']
    wt={};patch={};scores={}
    for m in ('qwen06','qwen35'):
        wt[m]={(r['id'],r['variant'],r['probe']):r for r in read(B/f'weather_{m}_text.jsonl')}
        scores[m]=pd.read_csv(B/f'weather_{m}_scores.csv').set_index(['id','variant','probe'])
        patch[m]=pd.read_csv(B/f'weather_{m}_patches.csv')
    for case in ('weather-00','weather-05','weather-16'):
        text+=['### '+case,'', FENCE+'text',wt['qwen35'][case,'original','decision']['text'],FENCE,'',
          '交换天气时改动两区的天气，改包色时保留天气，改目的地时仅切换最后的地名。下表跟踪每道原题的正确候选，两候选归一化后以百分比表示。','',
          '| 模型 | 实际探问 | 原题正确候选 | 原题 | 交换天气 | 改包色 | 改目的地 | 天气供体写入后 | 同范数随机后（3 种子均值） |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|']
        for m,l in [('qwen06',13),('qwen35',15)]:
            for probe in ('destination','weather','decision'):
                r=wt[m][case,'original',probe];direction=1-2*r['gold'];p=patch[m]
                ctl=p[(p.id==case)&(p.layer==l)&(p.probe==probe)&(p.edit=='weather')&(p.direction=='forward')]
                fields=[sigmoid(scores[m].loc[(case,v,probe),'margin0']*direction)*100 for v in ('original','weather','irrelevant','destination')]
                fields.extend([np.mean(sigmoid(ctl[ctl.method==meth].after_margin0*direction))*100 for meth in ('related','random')])
                text+=['| '+' | '.join([m+' L'+str(l),r['text'].splitlines()[-1],r['labels'][r['gold']]]+[f'{v:.2f}%' for v in fields])+' |']
        text+=['']
    sc=pd.read_csv(B/'natural_screen.csv').set_index('id');sel=read(B/'natural_selected.jsonl')
    text+=['### 从真实来源构造的决策题','',
          '下文逐行引用实际三元组。部分样本调整了原测试实例的位置或修改了提问方式。概率跟踪原金标，两候选归一化。两种批形的 FP32 复核见 natural_screen.csv。','']
    display=[]
    for corpus in ['ProofWriter','OpenThoughts']:
        if any(r['corpus']==corpus for r in sel):display.append(next(r for r in sel if r['corpus']==corpus))
    for r in sel:
        if len(display)>=4:break
        if r['family'] not in {v['family'] for v in display}:display.append(r)
    for r in display:
        a=sc.loc[r['id']];dist=r['audit']['distance'];edits=[]
        for key in ('flip_premise','irrelevant_ctrl'):
            lines=[(x,y) for x,y in zip(r['orig'].splitlines(),r[key].splitlines()) if x!=y]
            edits.append(' / '.join(f'“{x}” → “{y}”' for x,y in lines))
        text += [f"**{r['id']}**　{r['corpus']}，来源题族 {r['family']}。",'',
               f"原文问题结尾　“{r['orig'].splitlines()[-1]}”。候选为 {r['options']}，原题答案为 {r['options'][r['gold']].strip()}。",'',
               f"关键编辑（距作答 {dist[0]} token）　{edits[0]}。",'',f"无关编辑（距作答 {dist[1]} token）　{edits[1]}。",'',
               f"三次原金标概率分别为 {sigmoid(a.orig):.2%}、{sigmoid(a.flip):.2%}、{sigmoid(a.irrel):.2%}，原金标对数赔率分别为 {a.orig:+.3f}、{a.flip:+.3f}、{a.irrel:+.3f} nat。",'']
    text+=['### 两个官方中层字典中对关键编辑响应最大的十个特征','',
           '按入选样本作答位置的平均绝对因果差值排序。最高激活片段的搜索范围是入选原题及 30 条真实长轨迹的前 2,048 token，严格排除第 0 位置。','',
           '| 层 / 排位 | 特征 ID | 条件改动 / 无关改动的绝对变化 | 最高激活词元和逐字片段 |',
           '|---|---:|---:|---|']
    for r in read(B/'natural_top_features.jsonl'):
        quote=r['snippet'].replace('|','¦').replace('\n',' ')
        text += [f"| L{r['layer']} / {r['rank']} | {r['feature']} | {r['causal_abs']:.3f} / {r['ctrl_abs']:.3f} | {r['token']} · {quote} · {r['id']} |"]
    text+=['','### 在模型学会查表之后读三张 SAE 特征图','']
    folder=B/('dualactual_seed17' if (B/'dualactual_seed17/step_level/forecast.csv').exists() else 'lookup_seed17')
    li=json.loads((folder/'map_cases.json').read_text())[:3]
    for i,r in enumerate(li):
        text+= [f"**{r['case']}**。两张关键表项位于第 {r['source_pos'][0]}、{r['source_pos'][1]} 个词元（从 0 计数）。",'',FENCE+'text',r['text'],FENCE,'',f"[词元到前文注意力图与特征依赖图]({B}/case_map_{i+1}.png)",'']
    text+=['特征依赖颜色对应辅助探针预测的局部梯度乘激活，方向来自输入位置到下一步被预测的 SAE 坐标。模型检索的证据需结合原模型前向和干预判断。','']
    (B/'cases_B.md').write_text('\n'.join(text))
if __name__=='__main__':main()
