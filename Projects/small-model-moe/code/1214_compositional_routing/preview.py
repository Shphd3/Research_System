"""Offline teaching material built from the reviewed fixtures, without predictions."""
import argparse
import json
from pathlib import Path
from roster import FIELDS, VALUES
from verify import read, checked


def draw(data):
    records = {tuple(y["oracle"]): (x, y) for x, y in data
               if y["board"] == 0 and y["view"] == "original"}
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 482" width="1080" height="482" role="img" aria-labelledby="title desc">
<title id="title">同一张名册，筛选条件从姓张改为东区</title>
<desc id="desc">横向四列是四个姓氏，纵向四行是四个工作区。蓝色标出四名外科医生。左图只看张姓一列选中10号。右图只看东区一行选中12号。号码来自名册原行号。这是数据规则。</desc>
<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;fill:#18324a} .b{font-weight:700}</style>
<rect width="1080" height="482" rx="18" fill="#f7f9fb"/>''']
    add = parts.append

    def label(x, y, s, size=16, color="#19354b", anchor="middle", bold=False):
        style = ' class="b"' if bold else ''
        add(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" style="fill:{color}"{style}>{s}</text>')

    label(26, 40, "同一份名册，换一条筛选条件", 25, anchor="start", bold=True)
    label(1052, 39, "蓝点是外科医生　·　数字是原行号", 17, "#42617a", "end")
    for panel, s in enumerate([(0, 1), (1, 2)]):
        x, y = records[s]
        offset = 19 + 530 * panel
        add(f'<rect x="{offset}" y="62" width="512" height="376" rx="16" fill="white" stroke="#dce5ec"/>')
        label(offset + 21, 97, ["找姓张的外科医生", "找东区的外科医生"][panel], 21, anchor="start", bold=True)
        label(offset + 491, 97, ["东区、早班是备注", "姓张、早班是备注"][panel], 15, "#526b80", "end")
        for col, surname in enumerate(VALUES[0][:4]):
            label(offset + 131 + col * 103, 137, surname, 17, "#975403" if col == panel == 0 else "#536b7e", bold=col == panel == 0)
        for row, region in enumerate(VALUES[2][:4]):
            label(offset + 39, 183 + row * 55, region, 17, "#975403" if panel == 1 and not row else "#536b7e", bold=panel == 1 and not row)
        for i, (surname, job, region, _) in enumerate(x["rows"], 1):
            a, b = VALUES[0].index(surname), VALUES[2].index(region)
            xx, yy = offset + 82 + 103 * a, 152 + 55 * b
            match = i in y["answers"]
            focus = (b == 0 if panel else a == 0)
            surgeon = job == VALUES[1][0]
            fill = "#105347" if match else "#ffebc8" if focus else "#f0f4f7"
            add(f'<rect x="{xx}" y="{yy}" width="98" height="49" rx="7" fill="{fill}"/>')
            if surgeon:
                dot = "#80ceff" if match else "#1673cd"
                add(f'<circle cx="{xx+23}" cy="{yy+25}" r="6.3" fill="{dot}"/>')
            label(xx+51, yy+32, str(i), 21, "#ffffff" if match else "#104f98" if surgeon else "#536b7e", bold=surgeon)
            if match:
                add(f'<path d="M{xx+72},{yy+25} l5,5 10,-12" stroke="white" stroke-width="3" fill="none"/>')
        label(offset+256, 412, f'{"张姓列" if not panel else "东区行"}里只有一个蓝点，选第 {y["answers"][0]} 行', 18, "#105347", bold=True)
    label(540, 468, "两道题都提到姓张、外科医生、东区和早班。图中显示标准答案，尚无模型预测。", 16, "#445d72")
    return "\n".join(parts) + "\n</svg>\n"


def build(out):
    data = read(out)
    checked(data)
    tables = []
    for n in sorted({y["board"] for _, y in data}):
        groups = {}
        for x, y in data:
            if y["board"] == n:
                v = groups.setdefault(y["view"], {"rows": x["rows"], "items": {}})
                v["items"]["".join(map(str, y["oracle"]))] = dict(text=x["question"], **y)
        tables.append(groups)
    payload = json.dumps([FIELDS, tables], ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("viewer.in").read_text(encoding="utf-8")
    (out / "index.html").write_text(template.replace("@PAYLOAD@", payload), encoding="utf-8")
    (out / "roster.svg").write_text(draw(data), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    build(p.parse_args().out)
