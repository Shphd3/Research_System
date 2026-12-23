import json,re
def wiki():
    lines=[]
    for row in open('/data/share/wikitext-2-v1/wikitext-2-v1.json'):
        t=json.loads(row)['text'].strip()
        if re.fullmatch(r'= [^=].*?[^=] =',t):
            if lines:
                yield '\n'.join(lines)
            lines=[]
        elif t:
            lines.append(t)
    if lines:
        yield '\n'.join(lines)
