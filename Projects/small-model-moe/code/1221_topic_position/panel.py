from pathlib import Path
import os,ast,json,itertools
from tokenizers import Tokenizer
import numpy as np
root=Path(os.environ['OUT'])
tok=Tokenizer.from_file(os.environ['B']+'/hrj/gpt2-tokenizer.json')
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def dec(ids):return tok.decode(ids)
tree=ast.parse(Path('Projects/small-model-moe/code/1221_semantic/panel.py').read_text())
words=next(ast.literal_eval(t.value) for t in tree.body if isinstance(t,ast.Assign) and getattr(t.targets[0],'id','')=='words')
coarse='sports music math science'.split()
fine='football tennis piano guitar geometry algebra space biology'.split()
labels=[enc(' '+a)[0] for a in coarse]
assert all(len(enc(' '+a))==1 for a in coarse)
text=[' These pages are part of a short article. The editor has included the original notes and kept the order in which they first appeared.',
      ' A short note is included here for the reader. The author explains the background and provides an account of the issue in plain language.',
      ' The next part of the article was written for a general audience. Each section was reviewed by the editor before publication.',
      ' The final note was also included in the printed edition. This section was revised earlier in the year and is available here.']
# Fit each block to 32 with complete sentences. No topic words are used for padding.
def block(s):
 a=enc(s)
 n=32-len(a)
 endings=['','\n',' Read on.',' Please read on.',' Here is the text.',' Please read the text below.',' The text below is an example.',' The following is a brief example of this.',' These notes are provided for the interested reader.',' The editor included this note in the original article.',' The following note was added to the original article later.']
 opts=['','\n','\n\n',' See below.',' More follows.',' See the following note.',' A short note follows below.']
 for e,f in itertools.product(endings,opts):
  if len(enc(e+f))==n and len(enc(s+e+f))==32:return enc(s+e+f)
 raise ValueError((s,len(a),n))
base=[block(s) for s in text]
q=enc(' The main subject is')
rows=[]
for g,c,t,p in itertools.product(range(16),range(8),range(2),(1,3)):
 a,b=words[c].split('|')[g].split()
 s=[f' This article is about {a} and {b}. Both {a} and {b} are discussed in detail in the following section.',
    f' The author writes about {b} and {a}. The main discussion concerns {a} and {b} and their importance.'][t]
 blocks=base.copy();blocks[p]=block(s)
 ids=sum(blocks,[])+q
 rows.append(dict(row=len(rows),g=g,c=c,t=t,p=p,group=(c//4)*8+g//2,topic=coarse[c//2],sub=fine[c],clue=a+' '+b,block=dec(blocks[p]),text=dec(ids),ids=ids))
assert len(set(x['text'] for x in rows))==512
by={(r['g'],r['c'],r['t'],r['p']):r['row'] for r in rows}
for r in rows:
 for j,flag in enumerate(['near','other','sibling']):
  for loc,p in [('same',r['p']),('away',4-r['p'])]:
   c=r['c']^[0,2,1][j];i=by[r['g']^1,c,r['t'],p];d=rows[i]
   assert d['group']==r['group'] and set(d['clue'].split()).isdisjoint(r['clue'].split()) and r['row']!=i
   r[flag+'_'+loc]=i
if __name__=='__main__':
 print(rows[0]['text'],rows[1]['text'],len(rows),labels,sep='\n')
 assert all(enc(r['text'])==r['ids'] for r in rows)
 (root/'panel.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
