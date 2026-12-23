"""New, paired single-clue and time-binding prompts. No model-based selection."""
from pathlib import Path
import numpy as np,sys,json,itertools,hashlib
from tokenizers import Tokenizer
o=Path(sys.argv[1])
tok=Tokenizer.from_file(str(o.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def single(w):
    t=enc(' '+w)
    assert len(t)==1,w
    return t[0]
words=['doctor physician','lawyer attorney','plane aircraft','ship vessel','movie film','photo photograph','car automobile','bike bicycle']
labels=[[single(w.split()[j]) for w in words] for j in range(2)]
assert len(set(sum(labels,[])))==16
# Each line changes the underlying event. The same two events recur in reverse in the two-clue task.
text="""
prescribed a course of antibiotics|filed an appeal in court
diagnosed a patient with pneumonia|defended a client against criminal charges
read my X-ray and set my broken wrist|examined the witness under oath
performed a heart operation|negotiated a legal settlement
adjusted my medication after a checkup|drafted a will for a client
treated children at the local clinic|represented tenants in an eviction case
ordered blood tests for a new patient|advised the accused on entering a plea
wrote a prescription for my cough|filed a lawsuit against a contractor
reviewed my symptoms in the exam room|argued a case before a judge
diagnosed an infection and recommended treatment|prepared a legal defense for the trial
treated injured patients in the emergency room|presented a closing argument to the jury
decided whether I needed surgery|challenged a ruling in a higher court
referred a patient to a specialist|represented a company in a contract dispute
conducted my annual medical examination|advised a couple on divorce law
explained my diagnosis at the hospital|drew up a legally binding agreement
removed a tumor during surgery|moved to dismiss the criminal charges

took off from a runway|sailed out of a harbor
landed at an airport|dropped anchor in a bay
flew above the clouds|carried cargo across the ocean
extended its landing gear|lowered its lifeboats
was cleared for takeoff by the control tower|was guided into port by a tug
banked left in midair|docked at the pier
climbed to a cruising altitude of thirty thousand feet|navigated a narrow sea channel
touched down on the tarmac|tied up at the quay
left a white trail across the sky|left a foamy wake across the water
flew over the mountains on two engines|floated past the lighthouse
taxied to the terminal after landing|hoisted its sails before leaving port
hit turbulence during a flight|hit a reef and began taking on water
landed safely after a flight delay|carried containers through the canal
spread its wing flaps before landing|sounded its foghorn near the coast
flew in a holding pattern over the airport|crossed the strait with a full crew on deck
took off with a pilot and a copilot|was unloaded at the docks by the harbor crew

ran for two hours in a cinema|was a single still image in a family album
ended with a list of credits|was a snapshot taken at a wedding
had a cast of famous actors|was printed as a single image on glossy paper
won an Oscar for best picture|was a still portrait captured with a camera
premiered in theaters last week|captured a single moment with one click of the shutter
had opening credits and a soundtrack|showed one still frame in a silver frame
had a plot twist in the final scene|was a snapshot pinned to the fridge
featured a stunt sequence and a car chase|was taken with a single flash and printed
was a comedy shown at the cinema|was a single black and white snapshot
was directed by a famous filmmaker|was a passport picture with a white background
had subtitles and a surprise ending|was a still image taken with a phone
played to a packed theater on opening night|was a still portrait in a school yearbook
had a scene after the closing credits|was a snapshot in a wallet
was a drama with a runtime of ninety minutes|was an image taken at a single shutter speed
was released in theaters with a full musical score|was a framed snapshot of a sunset
had a screenplay based on a novel|was one still image in a wedding album

had a steering wheel and four doors|had two wheels and a pair of pedals
had an engine under the hood and four tires|had a chain that slipped off the pedals
was a sedan with a spacious trunk|had a saddle and a set of handlebars
was driven down the highway with the windows rolled up|was pedaled along a narrow trail
had airbags and a windshield|had a bell on its handlebars
was parked with its headlights and wipers on|leaned against a wall on its kickstand
had a back seat and a dashboard|had spokes and a pedal crank
had a broken windshield and a dented bumper|was ridden by a cyclist in a helmet
had an ignition key and a glove compartment|had thin wheels and curved handlebars
had a passenger seat beside the steering wheel|had a basket over the front wheel and pedals
was a convertible with a folding roof|was locked to a rack by its front wheel
had four wheels and a gasoline engine|had a rear derailleur and a chain
had a sunroof and rear seat belts|had a punctured tire and a loose pedal
was a hatchback with a rear windshield|was a two wheeler powered by pedaling
had an engine and a spare tire in the trunk|had training wheels and a small saddle
was driven with a clutch and a steering wheel|was pedaled uphill by a rider
"""
# Avoid presenting a target spelling as an exact clue in its contrast.
pairs=[z.splitlines() for z in text.strip().split('\n\n')]
assert [len(p) for p in pairs]==[16]*4
frames=[('met someone','person'),('noticed a craft','craft'),('saw something','item'),('saw a vehicle','vehicle')]
samples=[]
for task in ['one','two']:
 for pair,p in enumerate(pairs):
    verb,noun=frames[pair]
    for j,line in enumerate(p):
        ev=line.split('|')
        assert len(ev)==2
        assert not set(sum([w.split() for w in words[pair*2:pair*2+2]],[])).intersection(line.lower().split())
        rel='who' if pair==0 else 'that'
        for order,q,style,noise,side in itertools.product(range(2 if task=='two' else 1),range(2),range(2),range(2),range(2)):
            times=['morning','afternoon']
            day=['Monday','Friday'][noise]
            seq=[q] if task=='one' else [order,1-order]
            s=[]
            for moment in seq:
                what=ev[side^(moment!=q)]
                s.append((f'On {day} {times[moment]} I {verb} {rel} {what}.' if not style else
                          f'In the {times[moment]} on {day}, I {verb} {rel} {what}.'))
            # Distinct position of the day and time markers, identical queried suffix.
            tail=f' The {noun} from the {times[q]} was the'
            prompt=' '.join(s)+tail
            samples.append(dict(task=task,g=pair*16+j,pair=pair,example=j,order=order,q=q,style=style,noise=noise,
                                side=side,correct=2*pair+side,text=prompt,ids=enc(prompt),tail=len(enc(tail))))
for task in ['one','two']:
 part=[s for s in samples if s['task']==task]
 print(task,len(part),len({r['text'] for r in part}),min(len(r['ids']) for r in part),max(len(r['ids']) for r in part))
 assert len({r['text'] for r in part})==len(part)
 if task=='two':
    assert all(sorted(a['ids'])==sorted(b['ids']) for a,b in zip(part[::2],part[1::2]))
 assert all(len(a['ids'])==len(b['ids']) for idx,(a,b) in enumerate(zip(part,part[2:])) if idx%4<2)
(o/'facts.json').write_text(json.dumps(samples,ensure_ascii=False))
(o/'labels.json').write_text(json.dumps(dict(words=words,labels=labels)))
