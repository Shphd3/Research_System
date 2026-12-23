import sys,json,itertools,random
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
out=Path(sys.argv[1])
tok=Tokenizer.from_file(str(out.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
enc=lambda s:tok.encode(s,add_special_tokens=False).ids
def single(w):
 t=enc(' '+w)
 assert len(t)==1,(w,t)
 return t[0]
# Each pair of clues belongs to just one block.
words=[
'goalkeeper penalty|striker offside|midfielder assist|winger crossing|dribble pitch|header goal|defender tackle|referee foul|stadium kickoff|corner kick|cleats turf|forward scoring|league relegation|defense possession|captain squad|coach substitutions',
'racket serve|backhand baseline|forehand volley|Wimbledon champion|singles tournament|doubles partners|deuce advantage|clay court|tiebreak match|ace return|lob net|rally points|set break|Grand Slam|spin slice|Federer Nadal',
'keys pedals|keyboard recital|Chopin sonata|Steinway grand|ivory hammers|Beethoven concerto|fingers scales|nocturne prelude|octave chord|Mozart composition|sustain damper|arpeggio hands|upright tuning|etude melody|duet accompaniment|conservatory practice',
'strings frets|pick strumming|amplifier distortion|acoustic fingerstyle|electric solo|bass riffs|rock band|blues slide|neck fretboard|flamenco rhythm|capo chords|Hendrix performance|punk guitarist|metal shredding|plucking bridge|acoustics resonance',
'triangle angle|circle radius|square perimeter|polygon vertices|parallel lines|rectangle area|sphere volume|diameter circumference|hypotenuse length|cone height|cube edges|plane intersection|rhombus diagonals|tangent arc|trapezoid sides|similar triangles',
'equation variable|polynomial roots|matrix determinant|quadratic formula|factor expression|linear system|coefficients powers|vector space|eigenvalue basis|inverse function|unknown constant|exponent expansion|binomial theorem|inequality solution|substitution terms|rational fractions',
'stars planets|galaxy telescope|sun orbit|moon eclipse|comet asteroid|solar radiation|Mars Jupiter|nebula light|gravity universe|supernova explosion|Saturn rings|Venus Mercury|lunar surface|cosmic rays|Milky Way|distant galaxies',
'cells tissue|genes DNA|plants photosynthesis|protein enzyme|species evolution|organisms reproduction|bacteria growth|chromosomes inheritance|blood oxygen|nucleus membrane|mutation genome|animals adaptation|hormones metabolism|leaf chlorophyll|mammals organs|neurons brain']
names='sports music math science'.split()
items='football tennis piano guitar geometry algebra space biology'.split()
styles=['The article covers {a} and {b}.','This text discusses both {a} and {b}.','The focus here is on {b} as well as {a}.','In this passage, the author writes about {b} and {a}.']
rows=[]
for g,c,t in itertools.product(range(16),range(8),range(4)):
 a,b=words[c].split('|')[g].split()
 s=styles[t].format(a=a,b=b)+' The main subject is'
 rows.append(dict(text=s,g=g,t=t,y=c//2,fine=c,labels=list(map(single,names))+list(map(single,items)),task='topic'))
assert len(set(w for c in words for w in c.replace('|',' ').split()))==256
pairs='Alice Bob Mary John Tom Jack Anna James Emma David Sarah Paul Kate Mike Jane Peter Sam Ben Alex Daniel Lisa Mark Lucy George Chris Joe Robert Susan Steve Laura Helen Eric Linda Frank Grace Henry Amy Brian Rose Adam Tony Julie Carl Rachel Julia Jim Michael Nancy'.split()
colors='red blue green black white yellow purple brown orange pink gray gold'.split()
rng=random.Random(129)
for g in range(48):
 n=pairs[2*(g%24):2*(g%24)+2]
 a,b=rng.sample(colors,2)
 for q,f,t in itertools.product(range(2),range(2),range(4)):
  v=[a,b][::1-2*f]
  s=['{} chose {}. {} chose {}.','{} picked {}. {} picked {}.','The color for {} is {}. The color for {} is {}.','{} went with {}, while {} went with {}.'][t].format(n[0],v[0],n[1],v[1])
  rows.append(dict(text=s+' '+n[q]+' chose',t=t,y=colors.index(v[q]),labels=[single(a),single(b)],win=q^f,g=g,q=q,f=f,task='bind'))
math=[json.loads(x) for x in open('/data/share/MATH-500/test.jsonl')]
subjects=sorted(set(i['subject'] for i in math))
assert len(set(i['unique_id'] for i in math))==500 and len(subjects)==7
for g,r in enumerate(math):
 for t,field in enumerate(['problem','solution']):
  rows.append(dict(text=tok.decode(enc(r[field])[:88])+' The main subject is',t=t,g=g,y=subjects.index(r['subject']),task='math'))
(out/'panel.json').write_text(json.dumps(rows,ensure_ascii=False))
(out/'meta.json').write_text(json.dumps([names,items,colors,subjects]))
for task in ['topic','bind','math']:
 part=[x for x in rows if x['task']==task]
 print(task,len(part),len(set(x['text'] for x in part)),max(len(enc(x['text'])) for x in part))
