"""Prewritten held-out clues. Each row is used in exactly one independent crossed group."""
from pathlib import Path
import sys,json,itertools,re
from tokenizers import Tokenizer
o=Path(sys.argv[1])
t=Tokenizer.from_file(str(o.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
def enc(s):return t.encode(s,add_special_tokens=False).ids
text="""
teacher chef person professional
marked the pupils' homework|prepared a three course dinner
gave a lesson on fractions|prepared the sauce for a banquet
helped students learn to read|designed a menu for the restaurant
wrote a quiz on the blackboard|seasoned the soup before serving it
took attendance in the classroom|tasted the broth in the kitchen
explained algebra to the class|chopped vegetables for the evening service
handed out report cards|baked pastries for a wedding
graded a pile of exams|planned the dishes for a tasting menu
showed the class how to spell|trained new cooks in the kitchen
gave the pupils a spelling test|roasted a leg of lamb for dinner
assigned a chapter for homework|served a signature dish to the guests
held a lesson on local history|served fresh pasta at a restaurant

pilot farmer person professional
landed a jet on the runway|harvested a field of wheat
flew a helicopter over the city|fed the cattle before breakfast
checked the instruments in the cockpit|planted corn in a field
flew passengers across the ocean|drove a tractor through the fields
asked air traffic control for clearance|sold fresh eggs from the hens
took the aircraft above the clouds|milked the cows at dawn
announced the cruising altitude|collected hay for the winter
guided a jet through turbulence|grew rows of potatoes
flew a glider over the mountains|raised a herd of cattle
guided the plane toward the runway|watered a crop of vegetables
checked the flight plan before takeoff|repaired a fence around the pasture
spoke to the passengers from the cockpit|kept sheep and grew barley

singer painter person professional
sang the chorus on stage|mixed oils on a palette
recorded vocals in a studio|worked on a canvas with a brush
held a high note at the concert|made a portrait in oils
performed a solo at the opera|applied bright colors to a canvas
sang a duet with a friend|sketched a landscape on an easel
performed a song into a microphone|worked on a mural with colored brushes
sang in a band at the festival|finished a portrait in watercolor
sang the national anthem|mixed blue and yellow on a palette
performed a ballad on stage|set up an easel by the lake
sang the melody without accompaniment|exhibited landscapes at an art gallery
practiced vocal scales before the concert|used a brush to shade the portrait
sang lead vocals on the album|covered a canvas in red and gold

writer soldier person professional
finished a chapter of a novel|served in an infantry unit
published a collection of short stories|carried a rifle on patrol
sent a manuscript to a publisher|stood guard at the military base
signed copies of the new book|wore a uniform and carried a weapon
drafted a novel about the sea|guarded a checkpoint during the war
revised the ending of a story|fought on the front line
worked on a first draft of a book|marched with the rest of the troops
published a mystery novel|saluted a commanding officer
edited the dialogue in the manuscript|slept in the barracks after a march
created the characters in a novel|was deployed with an army unit
read a chapter from a new book|trained in combat at a military camp
finished a long biography|served in a platoon overseas

dog cat animal pet
barked at the mail carrier|purred on the sofa
wagged its tail and barked|meowed by the door
fetched a stick in the park|chased a mouse and purred
barked loudly at a stranger|slept on a warm lap and purred
chased a ball and brought it back|played with a ball of yarn
howled and pulled on a leash|climbed a scratching post
chewed a bone in the kennel|used a litter box
barked at a passing truck|rubbed its whiskers against my hand
fetched a tennis ball on command|meowed for a bowl of milk
guarded the house with a loud bark|purred and stretched its claws
went for a walk on a leash|curled up by the window and purred
dug up a buried bone|meowed from the top of a tree

hotel school building place
had a reception desk and guest rooms|had classrooms and a playground
offered room service to guests|had a bell that rang between lessons
had a lobby full of tourists|was full of pupils taking exams
rented rooms to travelers|held classes for children
had a desk for checking in|had desks and blackboards in every classroom
offered rooms by the night|was closed for the summer holidays
had a suite for visiting guests|had children lining up for lessons
offered a free breakfast with each room|had a library for young students
was booked by tourists for the weekend|held lessons in reading and math
had a sign advertising vacant rooms|had a principal and many classrooms
had a concierge and a row of elevators|welcomed new pupils in September
offered guests a late checkout|was packed with children carrying textbooks

piano guitar instrument object
had a row of black and white keys|had six strings and a long neck
stood beside a bench with three pedals|was strummed with a pick
had keys that moved small hammers|had a wooden neck with frets
had a keyboard with eighty eight keys|was worn on a shoulder strap and strummed
had a lid over the keyboard|had strings stretched over a round opening
had an ivory keyboard and a pedal|was played by strumming chords
had a stool in front of the keys|had a fretboard and tuning pegs
had keys for both hands and foot pedals|was plucked with a plastic pick
had rows of hammers behind the keyboard|had a hollow body with six strings
had a long keyboard and a music stand|had strings tuned with pegs on the neck
had three foot pedals below the keys|was plugged into an amplifier and strummed
had a full keyboard and a sustain pedal|was held across the lap and strummed

camera phone device gadget
had a shutter and a zoom lens|rang with an incoming call
was mounted on a tripod to take pictures|had a number for incoming calls
had a lens and a viewfinder|rang when a friend called
had a removable telephoto lens|received text messages and calls
was loaded with a roll of film|had a dial tone when lifted
had an adjustable shutter speed|had a handset and a dial
had a flash above the lens|rang and went to voicemail
had a viewfinder and a shutter button|was used to dial an emergency number
was fitted with a wide angle lens|rang in the middle of a call
took pictures with a long exposure|displayed the name of the caller
was focused through a viewfinder|vibrated when a call came in
was set up on a tripod with a flash|had buttons for dialing numbers
"""
rows=[s.splitlines() for s in text.strip().split('\n\n')]
assert len(rows)==8 and all(len(s)==13 for s in rows)
labels=[];cases=[]
for rs in rows:
    u,v,n1,n2=rs[0].split()
    for w in [u,v]:
        token=enc(' '+w)
        assert len(token)==1
        labels+=token
    assert all(len(enc(' '+w))==1 for w in (n1,n2))
    cases.append(dict(labels=[u,v],terms=[n1,n2],desc=[s.split('|') for s in rs[1:]]))
assert len(set(labels))==16
data=[]
for g in range(48):
    k,j=divmod(g,12)
    tags=[k,4+(k+j)%4]
    for order,syntax,phr,side0,side1,q in itertools.product(range(2),repeat=6):
        side=[side0,side1]
        sentences=[]
        for u in [order,1-order]:
            row=cases[tags[u]];noun=row['terms'][0]
            art='an' if noun[0] in 'aeiou' else 'a'
            clue=row['desc'][j][side[u]]
            if syntax:
                rel='who' if not u else 'that'
                sentences.append(f'I saw {art} {noun} {rel} {clue}.')
            else:sentences.append(f'The {noun} {clue}.')
        prefix=' '.join(sentences)
        ask=cases[tags[q]]['terms'][phr]
        prompt=prefix+' The '+ask+' in the story was the'
        answers=[2*tag+side[u] for u,tag in enumerate(tags)]
        ids=enc(prompt)
        words=[w for tag in tags for w in cases[tag]['labels']]
        assert not any(w in re.findall('[a-z]+',prompt.lower()) for w in words),prompt
        data.append(dict(g=g,order=order,style=syntax,phrase=phr,q=q,cats=tags,both=answers,correct=answers[q],text=prompt,ids=ids))
assert len(data)==len(set(r['text'] for r in data))==3072
for a,b in zip(data[::2],data[1::2]):
    assert len(a['ids'])==len(b['ids']) and sum(u!=v for u,v in zip(a['ids'],b['ids']))==1
print(len(data),len(labels),min(len(r['ids']) for r in data),max(len(r['ids']) for r in data))
(o/'vocab.json').write_text(json.dumps(dict(rows=data,labels=labels,concepts=cases)))
