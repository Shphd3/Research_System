"""Rebuild the diagrams and render the saved E01 results. No model calls."""
import json
from html import escape
from math import exp
from pathlib import Path

OUT = (Path(__file__).resolve().parents[4] /
       "research/small-model-moe/main/research_notes/1213_attention_learning/figures")
INK, DIM, GRID = "#102D43", "#455F72", "#DDE6EB"
TEAL, LIGHT, GOLD, BLUE = "#006F65", "#D4F0E9", "#FFBF65", "#2355A4"
WHITE, GRAY = "#FFFFFF", "#F1F5F8"


def text(x, y, label, size=23, color=INK, weight=450, align="start"):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{align}">{escape(str(label))}</text>')


def rect(x, y, width, height, fill, r=0):
    return (f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" '
            f'rx="{r}" fill="{fill}"/>')


def line(x1, y1, x2, y2, color=GRID, width=2):
    return (f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" '
            f'stroke-width="{width}" fill="none"/>')


def panel(name, height, title, tag, description, body, source):
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}"
 viewBox="0 0 1000 {height}" role="img" aria-labelledby="title desc">
<title id="title">{escape(title)}</title>
<desc id="desc">{escape(description)}</desc>
<style>text{{font-family:"Noto Sans CJK SC","Source Han Sans SC","PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}</style>
<defs><pattern id="hatch" width="9" height="9" patternUnits="userSpaceOnUse">
<rect width="9" height="9" fill="#F6F8FA"/><path d="M-1,1 L1,-1 M0,9 L9,0 M8,10 L10,8" stroke="#A1B5C2" stroke-width="2"/></pattern></defs>
{rect(0,0,1000,height,WHITE)}
{rect(32,23,7,35,TEAL,3)}
{text(56,53,title,32,INK,700)}
{text(966,50,tag,21,TEAL,600,'end')}
{line(32,78,968,78)}
{body}
{line(32,height-53,968,height-53)}
{text(33,height-19,source,19,DIM)}
</svg>
"""
    (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")


def venue(cx, y, hall, team):
    """The two team plaques swap while the halls keep their positions."""
    selected = team == "青岚队"
    color = TEAL if selected else DIM
    shape = (f'<g transform="translate({cx} {y})">'
             f'<path d="M-78,-9 Q0,-78 78,-9 L87,0 H-87Z" fill="{color}"/>'
             + text(0, -10, hall, 22, WHITE, 650, "middle")
             + rect(-77, 2, 154, 50, LIGHT if selected else GRAY)
             + rect(-76, 2, 7, 50, color) + rect(69, 2, 7, 50, color)
             + rect(-82, 52, 164, 5, color, 2)
             + text(0, 36, team, 25, color, 700, "middle") + "</g>")
    return shape


def venues():
    # The background odds of West are 2:1. The record multiplies them by 4 or 1/4.
    body = text(247, 117, "保持提问，只换场馆安排", 22, DIM, 500, "middle")
    body += text(710, 117, "下一字是「西」的概率", 22, DIM, 500, "middle")
    for y, east, west, odds in [(188, "青岚队", "白沙队", .5), (327, "白沙队", "青岚队", 8)]:
        p = odds / (1+odds)
        body += venue(132, y, "东馆", east) + venue(350, y, "西馆", west)
        body += rect(493, y-6, 360, 42, GRAY, 6) + rect(493, y-6, 360*p, 42, TEAL, 6)
        body += text(965, y+25, f"{100*p:.1f}%", 29, INK, 700, "end")
    body += line(32, 265, 968, 265)
    body += '<path d="M733,144 V378" stroke="#8C5012" stroke-width="3" stroke-dasharray="7 6"/>'
    body += text(733, 412, "只凭背景 66.7%", 21, "#884709", 600, "middle")
    panel("venues", 492, "开幕式结束后，青岚队走进了 ___ 馆", "合成设定",
          "交换队伍与场馆的对应关系。西的条件概率从三分之一变为九分之八。虚线是只有背景时的概率。",
          body, "原对话第 7 轮与 V4 审阅稿的场馆例子重绘。概率由假设给定，未调用语言模型。")


def retention():
    body = text(35, 118, "把刚写入的变化记为 100 份，其中 65 份也会影响公共预测。", 23)
    x, scale = 273, 5.62
    body += rect(x, 149, 22, 19, TEAL, 3) + text(x+32,166,"只影响本簇",21)
    body += rect(x+185, 149, 22, 19, GOLD, 3) + text(x+217,166,"公共部分还剩下的量",21)
    body += rect(x+452, 149, 22, 19, "url(#hatch)", 3) + text(x+484,166,"已抵消",21)
    for y, label, left in [(195,"刚写入",65),(269,"公共偏移恢复一半",32.5),(343,"公共偏移完全恢复",0)]:
        body += text(34,y+31,label,23)
        body += rect(x,y,100*scale,44,"url(#hatch)") + rect(x,y,35*scale,44,TEAL)
        body += rect(x+35*scale,y,left*scale,44,GOLD)
        body += text(x+17.5*scale,y+31,35,23,WHITE,650,"middle")
        if left:
            body += text(x+(35+left/2)*scale,y+31,f"{left:g}",23,INK,650,"middle")
        body += text(966,y+32,f"{35+left:g}%",28,INK,700,"end")
    panel("retention",472,"一次长尾更新，后来还剩多少？","线性模型算例",
          "每行从同一笔变化出发。右侧依次为 100%、67.5%、35%。这是假设公共部分逐步恢复时的有效写入量。",
          body, "据《理论证明》命题一。设簇间不重叠，之后只做公共更新。百分比表示写入量。")


def noise():
    # PDF sections 3, 6.3 and A.1. Other clusters are calibrated and independent.
    H = sum(1/j for j in range(1,91))
    def freq(i):
        return .2/(i*H)
    def q(i):
        return 1/(1+exp(-(1+.4*((37*i+45)%90-45)/45)))
    p, target = freq(90), q(90)
    own = p*(target*(1-target)+(1-p)*(.68-target)**2)
    def transferred(group):
        return .1**2*sum(freq(i)*q(i)*(1-q(i)) for i in group)
    inside, outside = own+transferred(range(81,90)), transferred(range(1,81))
    body = text(34,117,"第 90 簇的平均信号保持相同。每行把隔离前的总方差记为 100%。",23)
    body += rect(34,148,22,20,TEAL,3)+text(66,166,"本组",21)
    body += rect(153,148,22,20,BLUE,3)+text(185,166,"公共",21)
    body += rect(271,148,22,20,GOLD,3)+text(303,166,"隔离掉的组外波动",21)
    body += text(966,166,"信噪比变为",21,DIM,550,"end")
    for y,label,pub in [(196,"已隔离公共更新",0),(310,"仍有公共波动",.8*.65*.99*.01)]:
        total = pub+inside+outside
        gain = total/(pub+inside)
        x,s = 234,556/total
        body += text(34,y+31,label,23)
        body += rect(x,y,inside*s,44,TEAL) + rect(x+inside*s,y,pub*s,44,BLUE)
        body += rect(x+(inside+pub)*s,y,outside*s,44,GOLD)
        body += text(966,y+33,f"{gain:.2f} 倍",30,INK,700,"end")
        body += text(790,y+75,f"总方差减少 {outside/total:.1%}",21,"#884709",600,"end")
    panel("noise",466,"分开同样的 80 个簇，为什么收益不同？","合成公式复算",
          "橙色是切断第 1 至 80 簇的更新后省下的方差。两行内分别归一，不能跨行比较绝对方差。",
          body, "据综合报告第 8 页。已读对位置，其余簇已拟合。两行的组外方差相同，总方差不同。")


def persistence():
    # Counts, not seed identities, from the report. Rows reuse the same 32 streams.
    body = text(34,117,"要求 90 簇的超额交叉熵都不超过 0.005 nat。每格代表一条训练流。",23)
    for y,label,n in [(150,"原步长，首次达标",32),(216,"原步长，持续达标",7),
                      (304,"只降 QK 步长，持续",7),(370,"只降 V 步长，持续",32)]:
        body += text(34,y+28,label,22)
        for j in range(32):
            body += rect(285+j*17.4,y,14.2,36,TEAL if j<n else "url(#hatch)",2)
        body += text(965,y+29,f"{n} / 32",27,INK,700,"end")
    body += line(34,278,966,278)
    body += text(34,455,"绿色为通过。持续达标要求连续 100 步。下两行各把一类参数的步长减半。",21,DIM)
    panel("persistence",535,"曾经学会的 32 次，有多少次能保持？","合成训练",
          "相同的 32 个种子按通过数排序展示。原设定 32 次首次达标，7 次持续达标。只减半 QK 仍有 7 次，只减半 V 后 32 次。",
          body, "据综合报告第 12–14、20 页。每次预算 15 万步，公共超额损失须全程不超过 0.001 nat。")


def measured():
    source = Path("/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/"
                  "models/qwen8/L28/one_step.json")
    comp = json.loads(source.read_text())["relative_steps"]["0.0001"]["comparisons"]
    body = text(34,118,"两种更新的幅度相同。横条越长，答案首词元损失下降越多。",23)
    body += rect(249,148,23,19,TEAL,3)+text(282,166,"保留原更新方向",21)
    body += rect(536,148,23,19,BLUE,3)+text(569,166,"去掉公共敏感部分",21)
    x0, scale = 249, 12700
    for j in range(5):
        x = x0+j*.01*scale
        body += line(x,193,x,413)
        body += text(x,441,f"{j/100:.2f}",19,DIM,500,"middle")
    body += text(955,441,"下降量（nat）",20,DIM,500,"end")
    for y,key,label in [(198,"common","公共题"),(318,"tail","低热度题")]:
        metric = key+"_delta_nll"
        pairs = comp["norm_matched_raw"][metric]["pairs"]
        body += text(34,y+35,label,24,INK,650)
        body += text(34,y+67,f"{pairs} 个文档对",21,DIM)
        for off,arm,color in [(0,"norm_matched_raw",TEAL),(50,"projected",BLUE)]:
            stat = comp[arm][metric]
            val = -stat["mean"]
            lo,hi = [x0-scale*v for v in reversed(stat["ci95"])]
            cy = y+off+17
            body += rect(x0,y+off,val*scale,34,color,3)
            body += line(lo,cy,hi,cy,INK,3)
            for x in (lo,hi):
                body += line(x,cy-8,x,cy+8,INK,3)
            body += text(963,cy+9,f"{val:.4f}",25,INK,650,"end")
    panel("measured",523,"去掉公共敏感部分，两组题的改善都变小了","真实模型单步",
          "Qwen3-8B-Base 第 28 层的等幅更新。只更新一层的 QKV，黑线是文档对重采样的区间。",
          body, "E01  ·  Qwen3-8B-Base 第 28 层，公共秩 8。黑线为文档对重采样的 95% 区间。")


def replay():
    body = text(34,116,"两份相同的模型，只有下排先学一次长尾事实。之后读相同的公共批次。",23)
    for j,y in enumerate([150,234]):
        body += rect(36,y,101,55,INK,7) + text(86,y+36,"同起点",21,WHITE,600,"middle")
        body += line(137,y+27,931,y+27,DIM,3)
        body += rect(170,y,185,55,TEAL if j else GRAY,7)
        body += text(262,y+36,"长尾更新一次" if j else "保持原样",22,WHITE if j else INK,600,"middle")
        for x,label in [(453,"公共批 1"),(644,"公共批 2"),(833,"公共批 k")]:
            body += rect(x,y,133,55,"#DDEAFF",7)
            body += text(x+66,y+36,label,21,BLUE,600,"middle")
        body += rect(785,y+7,41,40,WHITE) + text(806,y+36,"…",24,DIM,550,"middle")
    for x in (400,613):
        body += f'<path d="M{x},136 V301" stroke="#9EAFC0" stroke-width="2" stroke-dasharray="6 5"/>'
    body += text(34,338,"在同一份长尾留出集上，比较上排损失减去下排损失。",23)
    body += rect(34,363,449,65,LIGHT,9)+rect(507,363,459,65,"#FFF1DC",9)
    body += text(258,404,"差距保持　初次优势还在",23,TEAL,650,"middle")
    body += text(737,404,"差距缩小　再查哪一排变了",23,"#844307",650,"middle")
    panel("replay",514,"后续公共训练会抵消长尾收益吗？","实验提案 · 未运行",
          "同一起点，一排不做初始更新，另一排只走一次长尾步。随后两排按相同顺序分别学习同样的公共数据。",
          body, "建议在 0、1、4、16、64 步分别检查。两排都要看绝对损失，避免把对照追上误判成遗忘。")


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    for draw in (venues,retention,noise,persistence,measured,replay):
        draw()
