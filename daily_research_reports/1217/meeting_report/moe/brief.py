"""Build the committee brief and a single-file interactive companion without a server."""
from pathlib import Path
import html,json,csv,base64,re,datetime,sys,os,math
from plotting import ROOT,HERE,A,S,paths,single,rows,export,fig_all,fonts
import charts
from charts import P
sroot=ROOT/'synthetic_structure'
proj=Path('/data/250010109/Research_System')
log=proj/'research/small-model-moe/main/explore/1217_unet_moe'
anchor=proj/'research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_14_unet_moe_anchor.md'
def link(f):
    assert f.is_file(),f
    return os.path.relpath(f,HERE) if f.is_relative_to(proj) else str(f)
def read(f):return json.loads(paths(f).read_text())
def dataurl(f):
    return 'data:image/svg+xml;base64,'+base64.b64encode(paths(f).read_bytes()).decode()
def badge(k):return '<span class="index">'+html.escape(k)+'</span>'
def el(x):return html.escape(str(x))
def fmt(x,d=2):return f'{x:.{d}f}'.replace('-','−')
def jsonjs(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
h=fig_all()
formal='--confirm' in sys.argv
stage='正式确认' if formal else '开发结果'
qtag='ss3_confirm' if formal else 'ss3_development'
qs=sroot/'transfer'/qtag
stats=charts.synth(h,formal)
real_data=charts.real(h)
charts.wiki(h)
def ss(m,metric='change',c='c1n1',digits=2):
    return fmt(float(stats[m,metric,c]['estimate'])*100,digits)
def score(m,k):return float(single(real_data,model=m)[k])
def delta(arm,m='change',cell='c1n1',digits=2):
    x=single(paired,arm=P,metric=m,cell=cell,ref=arm)
    return ''.join((fmt(float(x['estimate'])*100,digits),' [',fmt(float(x['lo'])*100,digits),', ',fmt(float(x['hi'])*100,digits),']'))
paired=rows(qs/'contrasts.csv')
actual=rows(qs/'worlds.csv')
def run_sum(arm,k,c='c1n1'):
    return sum(float(v[k]) for v in actual if v['arm']==arm and v['cell']==c)
def ever(arm,key):
    return f"{int(run_sum(arm,key+'_num')):,}/{int(run_sum(arm,key+'_den')):,}"
def tps(arm):
    n=sum(v['arm']==arm and v['cell']=='c1n1' for v in actual)
    return f"{57344*n/run_sum(arm,'train_s'):,.0f}"
def min_pre(arm):
    return min(float(v['pre']) for v in actual if v['arm']==arm and v['cell']=='c1n1')
r3=read(sroot/'analysis/r3_no_old/report.json')
unique=sum(v['change_unique'] for v in r3)
assert unique==955 and sum(v['change_n'] for v in r3)==963
eg=read(S/'p9_example/example.json')
assert eg['split']=='development' and eg['world']==360010 and eg['target']['gold']=='orange'
assert len(eg['providers'])==2 and eg['old']['opaque_name']==7
assert eg['target']['opaque_name']==13 and eg['target']['intermediate']=='amber'
raw=eg['target']['document']['raw_text'].replace('<bos> ','')
assert raw.endswith('For Retail send')
sy={c:{'old':v['old_answer'],'out':v['by_model'],'demos':[p['answer_by_cell'][c]for p in eg['providers']]} for c,v in eg['controls'].items()}
assert [p['opaque_name'] for p in eg['providers']]==[2,17]
lm=read(A/'n11a_nested_examples/positions.json')
vocab=read(ROOT/'inputs/dclm/tokenizer.json')['model']['vocab']
tok={v:k.replace('Ġ',' ') for k,v in vocab.items()}
reals=[]
for row in lm:
    if row['F']!=835:continue
    t=''.join(tok[v]for v in row['previous_input_ids'])
    end='will be a' if row['G_active'] else "there's been a"
    assert t.endswith(end) and row['G']==72 and row['input_id']==257
    reals.append(dict(doc=row['doc'],offset=row['prefix_end'],prefix=end,word=tok[row['target']].strip(),G=row['G_active'],
        nll=row['six_nll'],select=row['pair_column']))
assert [x['word']for x in reals]==['list','lot']
example={'synthetic':sy,'observed':reals}
(HERE/'examples.json').write_text(json.dumps(example,ensure_ascii=False,indent=2))
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%m 月 %d 日 %H:%M')
wc='24 个独立家庭，每家 4 个配对世界' if formal else '2 个开发家庭，每家 4 个配对世界'
den='963 个改写、573 个保持原样，共 1,536 个' if formal else '76 个改写、52 个保持原样，共 128 个'
intro='尚老师在 1216 主要讨论 09:44 提出两个问题。不同特征会不会偏好同一类预测功能？较少见的功能能否接着公共预测往下做？这决定专家该共享什么、路由该选择什么。'
story='功能相似的特征可以互相借用一部分信息。仅靠特征共现选专家，尚未得到可靠收益。'
brief=(f'上次老师让我们先弄清特征有没有簇、长尾是否嵌套在公共知识里。我们把四个专家两两组合，实际让模型做六次预测。用同簇其他特征的经验挑专家，比打乱簇少损失 0.0033，但还输给原路由。细节和常见语境也确实更常一起出现，可加入配对信号没有让选择更准。'
       f'于是我们固定新题和答案，只改变旧规则是否有用、别的任务能否教同一种改法。在{stage}里，两项都满足时，{("963" if formal else "76")} 道从未教过的改写，传入选中的预测答对约 {ss(P,digits=0)}%，传入平均预测约 {ss("mean_cuv_5",digits=0)}%。'
       '我的建议是保留原生路由，把重点放在下一级能否复用上一级的实际预测。真实语料还需要独立验证。')
items=[]
def add(name,conclusion,cue,src):
    assert name in h and src.is_file()
    items.append((name,conclusion,cue,src))
add('cluster','按功能分簇能帮助选择专家，但原生路由仍然更好。',
    '每行用同簇其他特征的经验选专家，再减去该行对照的损失。打乱簇后差值为 −3.30 毫 nat，换成原生路由作对照则为 +10.94 毫 nat。1 毫 nat 等于 0.001 nat。',A/'n11a/paired.csv')
add('coverage','局部细节和有联系的全局语境更常同时出现。',
    '看同一输入词下的随机期望。每次正激活计一票，600,549 次与指定语境同时出现。反过来很少出现、正向至少覆盖一半且超出期望的关系仅 36/2,043 条。',A/'n11a_nested/coverage.csv')
add('signals','加入指定的特征配对，没有让专家选择稳定优于两路分别使用。',
    '全局特征能改进只看当前词的选择。最后两行比较加入配对后能多得多少。区间都经过零。这里评分用干预后真实下一词的损失。',A/'n11a/paired.csv')
add('functional',f'在两个条件都成立的合成任务里，传递选中的预测比传递平均预测更能答对未教改写。',
    f'看最后两行。其余训练设置相同，正确率为 {ss(P)}% 对 {ss("mean_cuv_5")}% 。只把路由分两级的模型为 {ss("nested")}% 。传递预测用四个一级专家与四个二级专家，训练时保留所有分支。',qs/'summary.csv')
add('switch','打断共同的改法或换掉教过的旧规则，未见改写的优势就大幅缩小。',
    '同一题的输入、答案和展示次数固定。共享只改变其他新方案的改法，旧预测可用只改变先教的旧方案。每行重新训练，模型没有看到实验条件。',qs/'summary.csv')
add('learning','快速更新让已教组合提早学会，单靠更快学习仍难答对未教组合。',
    f'只统计已教目标，横轴每一点对应一次完整评估。均值为五个曝光剂量的等权平均。平行与传递预测两组都能加快已教题的学习，两者未教改写为 {ss("par_cuv_5")}% 和 {ss(P)}%。',qs/'summary.csv')
add('retention','只复习旧题后，加入快速更新的模型仍能答对大部分已教新组合。',
    f'新题复习前后为 {ss(P,"seen")}% 和 {ss(P,"seen_review")}% 。另一个方向也必须核查。混合训练后，旧题中先前答对又答错的读数为 {ever(P,"old_risk")}。',qs/'summary.csv')
if formal:
    add('joint','相对于平坦和并行专家，传递预测的增益集中在两项条件都满足时。',
        '前两行先算每种方法的四格交互，再减去相应对照的交互。后两行只比较两项条件全开的未见改写。',qs/'contrasts.csv')
add('gate','只在原生门控最犹豫的位置换专家，也没看到簇带来的可靠增益。',
    '用新的 2,048 段做评分，允许在第二、第三名分差最小的一组替换第二名。全体目标都计入分母。三条区间均包含零。',A/'n11br/paired.csv')
add('baseline','小模型完整方案在整体损失上超过标准逐层 MoE，接近它的对照已能获得大部分收益。',
    '每行比较同一批评估词元。完整模型同时改了可见范围、位置表示和末层读法。最后一行只改变查询的来源，需看下一张放大图。',A/'eval_n10/contrasts.csv')
add('query','与只用深层查询相比，双来源查询的稳定优势主要在低频重复。',
    '同一键和同一组值保持不变。前三行比较仅用深层查询。重复项改善约 0.0149 nat，整体和首见的区间包含零。',A/'eval_n10/contrasts.csv')
add('rotation','末层保留一半无旋转头能大幅改善低频重复，同时牺牲一部分低频首见。',
    '这一项只改末层的旋转范围。比较两行符号。位置处理足以解释相当一部分改进，不能把完整模型的增益归给拆分 Q。',A/'eval_n10/contrasts.csv')
add('wiki','主题实验复现了重复项的降低，未能确认相关资料对首见有额外帮助。',
    '上两行测低曝光主题的绝对差。下两行先在每种模型内比较有无相关资料，再相减。每个主题的低曝光量都固定为 256 篇。',A/'wiki_n12/paired.csv')

