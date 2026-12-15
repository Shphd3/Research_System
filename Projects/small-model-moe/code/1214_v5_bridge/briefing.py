"""Build a self-contained, local-only meeting deck. All interactive controls select measured rows."""
from pathlib import Path
import base64, csv, gzip, hashlib, html, json, re, subprocess, sys, os
import markdown
from bs4 import BeautifulSoup
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).parent
DEST=ROOT/'daily_research_reports/1214/meeting_report/v5'
K=Path('/data/250010109/tools/markdown-pdf/node_modules/katex')
SRC=DEST/'data'
deck=[
# key, short title, one-sentence point, notes, methods section
('overlap','65% 的分母','旧值 64.77% 可以复现。逐题算是 18.23%。换成同页复制参照是 4.39%。',
 '从上面联合 QKV 的三行开始。旧式先把每种关系的梯度平均。改成逐题累计，题与题之间会抵消的更新也进入了分母。复制是另一项参照。两次改动各回答一个问题。三个读数都无法单独识别 V5 的公共坐标。',2),
('example','真实问答与求导','同一题改变证据，答案应当变。直接要求复制时，改正文不应改变答案。',
 '看 Endpeace。这一行在 Qwen3-0.6B Base 第 19 层，对正确首词元 Jon 的全词表损失求导。按热门参照，Q、K、V 的投影占比分别为 55.43%、58.33%、28.90%。改用复制为 12.67%、8.01%、6.15%。联合八个方向需另拟合。',1),
('large','8B 跨层复测','第 24 层逐题重叠最高的是 V，第 28 层换成 Q。层位会改变判断。',
 '从零编号。即使在同一模型、同一批题上，层间排序也会变。8B 两层各做过一个流的后续更新复核。下一页的三流对照和后面的短训来自 0.6B，不能混为同一模型。',2),
('replay','写入之后','额外一步的优势只剩 15.97%。两组损失都降低了，跳过那一步的模型追了上来。',
 '每种关系单独写一次。两边都再看 64 个相同批次。把已写与跳过的留出损失相减才能拿到这一步的额外收益。复制、普通续写作为后续来源时，初始优势分别保留 61.35%、98.65%。这与参数位移保留不同。',4),
('transfer','平均迁移与波动','在这个起点，拿走其他关系的梯度，会同时拿走有益迁移。',
 '固定目标半批。比较其余半批不更新、只用平均梯度、用随机梯度。净帮助等于平均帮助减波动代价。V5 里其他簇都已拟合的条件在这里尚未满足。一步有益并不保证长期混训更好。',5),
('trying','真实题的反例','原题过关并不保证会跟随新证据。即使首词元损失降到 0.023，也要实测换证据。',
 '同一题给两种段落顺序。原文两个顺序都选对的是 8/8，交换后为 0/8。两个姓名长度不同。改按首词元仍为 0/8，按候选平均词元损失为 1/8。例子是事后选取，分档观测重复使用同一批事实。',10),
('qa-gates','真实问答的质量门槛','每条事实要在原文、交换和无关改写的两个顺序中六次全对。检查 80 条事实。',
 '先过复制保护，再检查首词元损失，最后看完整答案。总数至少 64/80，每关系至少 14/20。每 20 步观察一次，连续三次合格。开发扩展后全分 7/8，统一共享 4/8。扩展也换了抽样流。',10),
('matched','同一步长，分哪一块','通过数明显不同。末次整答率约 81%。现在不能报真实模型的同质量加速倍数。',
 '共享、只分 QK、只分 V、全分分别 0、1、5、7 条通过。全分概率更高，严格整答与共享差 −0.31 个百分点。八条流重复同一套事实。步长取自全分开发值。更强的共享对照是调权和只训练长尾。',10),
('protect','公共题能承受多少退步','最多容许 3 道明显退步时，单支 0/8。放宽至 8 道，单支和全分同为 7/8。',
 '事后改判据，不重训。全分的长尾参数只收到长尾梯度。因此把公共题也送给它，等价于一套共享参数把公共梯度置零。复制均值变好，仍有个别样本变差。要先决定是否必须保护这几道题。',10),
('signals','为什么 QK 和 V 不一样','位置读准后，QK 收到的误差会缩小。标签仍有随机性，V 仍可能被反复推动。',
 '原生 V 是矩阵。图中 v 是沿当前答案方向的一个有效增益。两段颜色一致时，改位置也不改变内容。两段相反时，位置才影响结果。后期若内容增益已经合适，调小 V 步长可能减少越界。',3),
('keep','恢复需要时间','即使公共坐标占 65%，也只有恢复得足够久，保留部分才接近 35%。',
 'V5 先写入，再只做公共更新。以公共期望梯度近似等于曲率乘偏移为前提，公共坐标每步乘一个衰减系数。这里讨论写入方向。答题收益还取决于损失面和两边的共同学习。',4),
('substitute','把读数放回推导','条件推算从 33.08 倍降到约 12 倍。理想路由、分组步长和 90 簇频率仍是给定条件。',
 '共享时间取最慢簇的单簇所需进度除以步长、频率及保留比。分离按组给步长。两者之比才是表中倍率。联合逐题 18.23% 对应 14.16 倍。逐块候选分差对应 11.89 倍。都不是语言模型实测速度。',8),
('only-kappa','只隔离公共重叠值多少','按逐题复制的 4.39% 代入，只消除重叠为 1.045 倍。给足整套分离条件则为 11.66 倍。',
 '这是会前对接中“重叠小了还值多少”的直接回答。保持统一步长、公共位置分差和 V 共用范围。32 对复算从 1.036 到 1.066。改用逐题热门问答为 1.215 倍。消除重叠能解释的部分远小于全部收益。',8),
('decomposition','分离和步长各贡献多少','分开参数、隔离其他组、调大步长是三个操作。最大变化出现在调步长这一步。',
 'V5 主结果中 Q、K、V 都和公共分支分开。每个专家仍有十簇共享 V 的部分坐标。按路径改变条件，倍率依赖顺序。只分 QK 相对基准 27.49 倍，只分 V 为 0.78 倍，也同时改变了步长。',8),
('relative','导师的 1% 和 10%','上次 0.01 的单位是半均方误差。按原目标能量换算，相对均方误差为 2%。',
 '会议里谈到 5% 时先说明口径。旧 V1 递推在 1% 到 10% 间的倍率很稳定。它不含新版有限批量的长期噪声约束。下页换到 V5，门槛的单位随之改变。',9),
('guarantee','选对证据的误差边界','在 V5 中，0.020 已能保证证据对应词排第一。0.006 进一步约束概率偏差。',
 '两类内容各占一半。如果任何一类选反或打平，超额交叉熵至少是其目标分布到五五开的 KL 的一半。90 簇里第 45 簇的这个界最低，为 0.02153。它约束偏好，不保证猜中随机标签。',9),
('thresholds','收紧精度后的变化','0.006 nat 时约 32 倍首次达标，连续达标只剩 6.50 倍。分离后的 V 减半可到 33.65 倍。',
 '这里是独立重算。原表该档是 5.21 倍，对应的首次是 31.77 倍。每批 8192，32 对。0.005 时全分只有 4 对过，原文是 7 对。右下方可切换 14 档，过不齐只看计数。',9),
('late','哪些误差让模型反复越界','直接让位置完全正确也没解决问题。只平滑 V 的短期波动，越界率从 67% 降到 15%。',
 '保持训练状态，只换评价读出。至少一簇超过 0.005 计一次越界。正确位置 70.16%，V 百步均值 14.96%，给出正确 V 为零。这个机制依赖位置和内容已学稳，不能推出所有任务的 V 都应该减半。',7),
('roster','中文名册，哪条线索有用','姓氏有时足够，有时误导，有时必须与职业合用。32 个位置共用一次注意力读取。',
 '沿用恒杰材料。公共姓氏题占 95%。两类低频要求各 2.5%，每类 12 个职业，合计 24 簇。每人另有独立随机核验码。直接用句末表示未过公共起点，句中字段换模板也失败。下一页只看固定字段和给定角色的受控读法。',11),
('roster-time','分支和更新量的混杂','只分 QK 的早期比较是 18.66 倍。全分后取消长尾更新放大，只剩约 1.06 倍。',
 '这是冻结语言模型表示上另训的检索头。V 为 32×32 矩阵。每步 256 题，所有长尾簇连续 100 步过线，并约束公共风险。比值按窗口起点。首先要把两种架构的长尾剂量对齐。',11),
('dose','相同长尾更新','共享和分 QK 读准长尾的时间相同。差别在共享的公共误差短时超限。',
 '共享只把长尾 QK 乘 20，最早第 18 步、最晚第 37 步出现公共误差超限，超限步数中位数为 3.5。公共位置却一个也没选错。若仅查达标窗口，8 条都通过。由此提出下一页的阶段性共享对照。',11),
('ramp','共享能否追平','共享方案前 100 步小一些就能守住预算。只分 QK 仍早确认，配对优势为 1.11 倍。',
 '另取八条新流。共享按 10 倍、先 10 后 20、分 QK 按 20 倍，确认步中位数 734.5、471、415。比值先逐对算再取中位。这个结果只适用于固定字段和已知任务。',11),
('badge','中文双记录，已知标签概率','原生语言模型直接看中文句子，按红蓝两个词计算概率。这样能知道离真实分布还有多远。',
 '公共题目标取模型起点预测，使公共期望梯度为零。四个职业乘两种要求，共八簇。三个模板组分开。训练只动 Qwen3-0.6B Base 第 27 层的一个键值组、32 个输入方向。该实验没有把答案位置交给模型。',12),
('retention','公共曲率的直接检验','按各方向恢复速度，64 步后预测保留 9.66%，实际 9.70%。只扣前八个方向会算成 6.53%。',
 '把公共曲率分解后，分别计算每个方向还能保留多少，再按写入能量相加。此处的小扰动、已拟合公共目标和期望更新都受控。能预测的是参数位移，没有由此推出正确率。',12),
('badge-long','长时间训练能否通过','6000 步仍无方案达到 0.010。早期 V 减半会拖慢拟合，后期也未稳定占优。',
 '最后一百步最差簇 KL，全分 0.0673，减半 0.0681。去掉所有抽样波动仍然不过。若连训练提示都尚未学到原要求，先查受限参数和任务冲突。不能把所有差距都归为 V 的稳态噪声。',12),
('decision','本次判断','下一轮用独立新事实比较共享调权、只分 V 和全分。先锁定允许的公共损伤。',
 '研究建议。复查同一质量、同一预算、同一训练位置数下是否仍有分支优势。整答和复制保护同时成立再谈步数。未学习路由，未匹配总参数和计算，未做整网预训练。',13),
('relations','哪几类题改变了结果','体裁和编剧贡献了大部分损失改善。作者题同时出现损失升高和整答率下降。',
 '每组只有 20 条事实，同文档对内不独立。按组列出结果是检查结论的适用范围。不能用这四个关系直接推断自然语言所有低频知识。',10),
('two-positions','两个位置的干预','先看两个候选一共分到多少概率，再看这两者之间选得准不准。',
 '直接提供两个候选首位置是一项带额外信息的干预。0.6B 在此主要增加了两候选的总概率。所有头各自选前两处反而使损失升到 2.178。',3),
('pooling','段内平均 V 的后果','把 V 取段内平均改变了词元内容，与把 V 分支拆开或只调其步长不同。',
 '0.6B 第 19 层，段内 V 余弦 0.131，跨段 0.137。按段平均损失增加 0.553 nat，原本在两个顺序和互换后四次都选对的 46 条里有 17 条失效。错位分段也丢 19 条。',3),
('dclm','自然频率和批间波动','批内的相关性让长尾事件更容易成群出现，也更容易整批缺席。',
 '同一大写词元搭配在局部文档复现是可数的事件。它无法覆盖全部知识需求。真实梯度投影方差随批量上升而下降，但这里下降慢于独立假设。',5),
('feedback','V 怎样影响 QK','原本 V 偏大。V 更快下降，让早期的位置梯度也变小，定位需要更久。',
 '只断开 V 的公共恢复，统一步长和簇间传递不变。32 对都慢约 1%。简化成无噪声、无跨簇传递的单簇梯度流，最慢的第 84 簇仍从 23782 延迟到 23956 步。这里只解释这组方程。',8),
('rules','两个梯度公式的分母','先平均再平方，会消掉题与题之间相反的更新。逐题累计时，这些更新仍计入。',
 'Q、K、V 各在自身权重空间用 128 条参考题拟合未中心化前八个方向。联合结果重新拟合。权重按 E01 的 871 条候选计数，三个 A0 检查点等权。',2),
('sources','会议依据与数据','以会前约定为序。原文、独立复算和真实模型上的测量分列。',
 '用底部的推导查看公式和附表。用换门槛重放原始统计。所有图和数值已嵌入，外部会议链接需要原有访问权限。',13)]


def render_math(w):
    script='''const k=require(process.argv[1]);const input=JSON.parse(require("fs").readFileSync(0,"utf8"));
const output=input.map(([s,d])=>k.renderToString(s,{displayMode:d,strict:"ignore",throwOnError:true,output:"htmlAndMathml",trust:false}));
process.stdout.write(JSON.stringify(output));'''
    value=subprocess.run(['node','-e',script,str(K)],input=json.dumps(w),capture_output=True,text=True)
    if value.returncode:
        print(value.stderr[-1800:]);raise ValueError('check math')
    return json.loads(value.stdout)

def tex_css():
    css=(K/'dist/katex.min.css').read_text()
    def font(m):
        f=(K/'dist'/m[1]).read_bytes()
        return 'url(data:font/woff2;base64,'+base64.b64encode(f).decode()+') format("woff2")'
    css=re.sub(r'url\((fonts/[^)]*?\.woff2)\) format\("woff2"\)[^;}]*',font,css)
    assert not any(not s.startswith('data:') for s in re.findall(r'url\(([^)]+)',css))
    assert css.count("@font-face")==20 and css.count("woff2;base64,")==20
    return css

def svg(key,tag='v'):
    s=(DEST/'figures'/(key+'.svg')).read_text()
    s=s.replace('aria-labelledby="a b"',f'aria-labelledby="{tag}{key}a {tag}{key}b"')
    for a in 'ab':s=s.replace(f'id="{a}"',f'id="{tag}{key}{a}"')
    return s.replace('<style>text{','<style>svg text{').replace(' .num{',' svg .num{')
def export_math(s):
    eq=[]
    def repl(m):
        d=m[1]=='['
        eq.append((m[2].strip(),d))
        return f'FMLAtoken{len(eq)}eq'
    temp=re.sub(r'\\([\[(])(.*?)\\[\])]',repl,s,flags=re.S)
    expressions=render_math(eq)
    print('compiled math blocks',len(eq))
    return temp,expressions
def reading():
    s=(DEST/'methods.md').read_text()
    s=re.sub(r'\[组会演示\].*?\n','',s,count=1)
    temp,expr=export_math(s)
    tree=BeautifulSoup(markdown.markdown(temp,extensions=['tables','sane_lists']),'html.parser')
    for a in tree.find_all('a'):
        adr=a['href']
        if adr.startswith('data/'):
            a['href']='#download';a['data-dl']=adr[5:]
            a['title']='下载 '+adr[5:]
        else:
            assert adr.startswith('https://'),adr
            a['target']='_blank';a['rel']='noopener noreferrer'
    secs=tree.find_all('h2')
    assert len(secs)==13
    for k,el in enumerate(secs,1):el['id']='sec'+str(k)
    for el in tree.find_all('table'):el.wrap(tree.new_tag('div',attrs={'class':'wideTable'}))
    for el in tree.find_all('img'):
        name=Path(el['src']).stem
        f=tree.new_tag('figure');f['class']='detailChart'
        f.string='CHARTtoken'+name+'end'
        el.parent.replace_with(f)
    ans=str(tree)
    ans=re.sub(r'FMLAtoken(\d+)eq',lambda m:expr[int(m[1])-1],ans)
    ans=re.sub(r'CHARTtoken([a-z0-9\-]+)end',lambda m:svg(m[1],'m'),ans)
    assert 'token1eq' not in ans and 'CHARTtoken' not in ans
    return ans, ''.join(f'<option value="{q}">{html.escape(el.get_text())}</option>' for q,el in enumerate(secs,1))

def panel(txt,hint,rows,foot):
    return (f'<div class="memo"><h2>{txt}</h2><p class="lead">{hint}</p><div class="paperRows">'
     +''.join(f'<div class="paperRow"><b>{a}</b><div><h3>{b}</h3><p>{c}</p></div></div>' for a,b,c in rows)
     +f'</div><p class="remark">{foot}</p></div>')
def special():
    old,each=render_math([(r'\widehat\kappa_{\rm mean}=\frac{\sum_i w_i \Vert\Pi \bar g_i\Vert^2}{\sum_i w_i \Vert\bar g_i\Vert^2}',False),
                      (r'\widehat\kappa_{\rm event}=\frac{\sum_i w_i\,\mathbb E_i \Vert\Pi g_t\Vert^2}{\sum_i w_i\,\mathbb E_i \Vert g_t\Vert^2}',False)])
    return {
     'decision':panel('当前证据支持在哪些条件下分开更新？','把“有没有重叠”“重叠会不会造成损伤”“分支值不值得保留”分开回答。',[
       ('真实证据','先看要保护哪些题，再比较分支','同一步长下全分持续通过 7/8。只分 V 为 5/8，只分 QK 为 1/8。整答率的差别仍不清楚。'),
       ('机制判断','公共恢复要看曲率和时间。其他长尾簇有时会帮忙','一次参数重叠测量无法同时给出损伤和加速。写入后追踪，以及删去来源的对照，更接近真正的影响。'),
       ('架构决定','先让共享方案也能按阶段调步长','中文检索里只分 QK 仍有 1.11 倍优势。原生中文双记录全未达标。现有结果不支持普遍把 V 步长减半。')],
       '实际路由正确率、额外参数、等算力效果和完整预训练收益都尚未测定。'),
     'rules':panel('同一批题，两种投影各保留了什么？','每道题取正确答案首词元的全词表损失。对 Q、K、V 权重分别求导，得单题梯度 g。',[
       ('先求平均',old+'　　64.77%','先在每个关系内把梯度相加求均值。题与题之间相反的部分会抵消。'),
       ('逐题累计',each+'　　18.23%','逐题算投影能量和总能量，在每组内平均，按同一组权重加总，再相除。'),
       ('为什么变','在 A0 训练至 37B 词元时，先平均保留了 78.79% 的投影能量','总梯度能量只剩 20.44%。原本的 17.12% 乘 78.79 再除以 20.44，得到该阶段的 66.00%。')],
       'Π 是热门参照梯度前八个方向的投影。前两项为三个训练阶段的等权均值，末项举单个阶段。'),
     'sources':panel('对接记录、文档版本和验证范围','记录中的提问决定讲述次序。本轮实验明确写下了分母、输入、预期和失败标准。',[
       ('精度问题','12 月 11 日　尚老师追问从 1% 到 10% 会发生什么','04:57、05:57、09:41–09:50。核查旧损失的单位，再用 V5 比较首次与持续达标，最后对照真实整答。'),
       ('会前对接','12 月 13 日　黄睿钧建议先出实测，再把读数放回推导','03:04 起讨论按段平均 V。05:39 提及恒杰材料。09:32–10:34 确认先测、再推、最后做合成验证。'),
       ('实验对象','E05–E09　A0、Qwen3 Base、V5 数值复核、两套中文任务','真实 QKV 梯度含 8B。160 步混训与中文模型使用 0.6B。恒杰材料提供字段和冲突设计，实验另行实现。')],
       '会议出处见推导第 13 节。原表与复算差异、失败条件及分组分母均保留在配套数表中。')}
def rows(name):
    return list(csv.DictReader(open(SRC/(name+'.csv'))))
def panel_data():
    t=rows('v5-thresholds')
    q=rows('qa3-sensitivity')
    a=rows('qa3-public-limit')
    assert len(t)==14 and len(q)==192 and len(a)==8*67
    extra=[v for v in rows('v5-kappa-contrast') if v['measure']=='start' and v['treatment'] in ['isolate','M']]
    assert len(extra)==13*2*14
    return dict(v5=t,extra=extra,bounds=rows('choice-bounds'),v1=[v for v in rows('v1') if v['ref']=='rounded'],qa=q,
            protected=[v for v in a if v['tag'] in ['tail_only','all']])
def pack():
    data={}
    for p in sorted(SRC.iterdir()):
        if p.suffix not in ('.jsonl','.json','.py','.csv'):continue
        data[p.name]=base64.b64encode(gzip.compress(p.read_bytes(),compresslevel=7,mtime=0)).decode()
    return data
def build():
    article,chapters=reading()
    sheets=[];nav=[];hints=[];specials=special()
    for i,(key,short,point,note,sec) in enumerate(deck,1):
        cat='真实测量' if i<=9 else '公式与敏感性' if i<=18 else '中文合成验证' if i<=25 else '判断' if i==26 else '备查'
        picture=svg(key) if key not in specials else specials[key]
        prefix=f'<i></i> {cat}'
        sheets.append(f"""<section class="sheet{' selected' if i==1 else ''}" id="p{i}" aria-label="{i} {short}">
          <header><span>{prefix}</span><span>注意力更新怎样影响长尾学习</span><span>{i:02}　/　{len(deck):02}</span></header>
          <div class="picture">{picture}</div>
          <footer><b>要点</b><span>{html.escape(point)}</span></footer>
          </section>""")
        nav.append(f'<button class="entry" data-page="{i}"><i>{i:02}</i><span>{short}</span><small>{cat}</small></button>')
        hints.append(dict(name=short,note=note,sec=sec,fig='' if key in specials else key))
    doc=(HERE/'deck.html').read_text()
    for key,value in [('PRINT_BODY',''.join(sheets)),('STYLE_MATH',tex_css()),('GUIDE',''.join(nav)),('ARTICLE',article),('CHAPTERS',chapters),('FONTRIGHTS',(K/'LICENSE').read_text().replace('--','- -')),('METAS',json.dumps(hints,ensure_ascii=False)),('EXPS',json.dumps(panel_data(),ensure_ascii=False)),('PACK',json.dumps(pack(),separators=(',',':')))]:
        placeholder='{{'+key+'}}'
        assert doc.count(placeholder)==1,key
        doc=doc.replace(placeholder,value)
    (DEST/'brief.html').write_text(doc)
    print('deck',len(sheets),'html bytes',len(doc.encode()))
if __name__=='__main__':build()
