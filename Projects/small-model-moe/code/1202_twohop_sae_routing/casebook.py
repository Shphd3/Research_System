"""Assemble the requested casebook from the three verified track outputs."""
from dispatch import ROOT

def append_part(path, depth):
    text=path.read_text().replace(str(ROOT)+'/', '')
    pieces=[]
    fenced=False
    for line in text.splitlines():
        if line.startswith('```'):fenced=not fenced
        if line.startswith('#') and not fenced:
            line='#'*depth+line
        pieces.append(line)
    return '\n'.join(pieces)

parts=[
'# 两跳查表、长程特征与训练路由案例册\n\nA 中给出原表、模型自己生成的中间数字和最终分数。B 中的天气概率均在标出的两个选项内归一化；自然题逐条保留源题、编辑和关键片段。C 中先列训练比较，再按簇给出随机抽取的题面，其中提供终点与真实检索分别列出。\n',
append_part(ROOT/'A/cases_a_cn.md',1),append_part(ROOT/'B/cases_B.md',0),
append_part(ROOT/'C/cases_c_cn.md',1)]
(ROOT/'cases_1202_cn.md').write_text('\n\n'.join(parts)+'\n')
