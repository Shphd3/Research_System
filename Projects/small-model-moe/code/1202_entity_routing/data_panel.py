"""E03 panel interchange. All positions and answer classes are zero-based."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/data/250010109/MoE_Router/experiments/1202_entity_routing/data')
FREQ = (16, 8, 3, 1)
OPTIONS = (('rain','snow','mist','sun'), ('north','south','east','west'),
           ('heat','cold','fire','acid'), ('basic','full','limited','standard'))
PEOPLE = ('Ada Alice Amy Ava Bea Beth Carl Dan Dave Dawn Ella Emma Eric Erin Eve Finn Gail Gina Hank Hope Hugo Iris Ivan Jack Jane Jean Jess Joan John Jude Judy June Lara Leah Leon Liam Lily Lisa Lois Lucy Luke Mark Mary Maya Mike Mira Neil Nick Nina Noah Nora Owen Paul Pete Roy Ruth Ryan Sam Sean Seth Theo Tina Tony Will Zoe Aaron Helen David Henry Jeff James Clare Claire Leslie Mae Marie Noel Phil Sue Tim').split()
ENTITIES = tuple(x.split() for x in (
    'Paris Rome Lima Oslo Delhi London York Sydney Denver Boston Dover Berlin Tokyo Venice Lyon Miami Salem Perth Dublin Florence Bristol Cairo Seoul Lisbon Milan Austin Geneva Dallas Lagos Naples Tampa Madrid Manila Bern Pune',
    'Falcon Raven Eagle Fox Tiger Wolf Lion Bear Swan Hawk Crow Shark Whale Coral Pearl Iron Oak Pine Cedar Ash Gold Silver Navy Amber Mercury Mars Comet Jet Copper Harbor Lake Birch River Sand Elm Swift Jade Ruby Orion Solar Summit Anchor Crown',
    'shield coat case glove bag bowl box boot ring belt scarf cloak shell bottle vest rope jacket mask cushion fork key frame shirt sleeve cap brush cover bucket board mat sock tent chair pipe blanket flask plate jar binder tote helmet fabric cape pad cup lens spoon rack tray band',
    'Reed Hale Blake Wells Wade Grant Marsh Hall Green Shaw Wood Moss King Chase Gray Bell Cole Ford Lane Bright Nash Kent Todd Hayes Park Cox Ross Stone May Ward Lowe Dean Dale Price Ray Hart Hill Frost Bond Burke Reid'
))
# Content vocabulary for the head and rare query is disjoint apart from names and stopwords.
ASK = (
    ('What weather does {p} face at work?', 'Which forecast applies to {p} on the job?',
     'Before {p} commutes, which condition should the bulletin mention?',
     "Packing for {p}’s assigned municipality, which atmospheric outlook belongs on the itinerary?"),
    ('Which direction does the team of {p} travel?', 'What bearing will the squad of {p} follow?',
     'A dispatcher is tracing the crew that includes {p}. Which heading goes on the map?',
     'Chart the onward course of the unit fielding {p}. Where is it bound?'),
    ('What hazard does the item held by {p} resist?', 'Which threat can the object carried by {p} withstand?',
     'An inspector examines the equipment in the hands of {p}. What exposure can it tolerate?',
     "Assess the protective capacity of {p}’s possession. Which peril is it proof against?"),
    ('What access level does the supervisor of {p} grant?', 'Which clearance is issued by the manager of {p}?',
     'A visitor badge for {p} needs approval from the line chief. Which grade should be recorded?',
     "Follow {p}’s chain of command. Which privilege tier will the overseer authorize?")
)
LINKS = ('{p} works in {x}.', '{p} belongs to team {x}.', '{p} holds the {x}.', '{p} reports to {x}.')
RECORDS = ('In {x} and {y}, expect {a} and {b}, respectively.',
           'Teams {x} and {y} travel {a} and {b}, respectively.',
           'The {x} and {y} resist {a} and {b}, respectively.',
           'Leaders {x} and {y} grant {a} and {b} access, respectively.')
VARIANTS = ('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit')


def filename(split, variant='orig', distance=0):
    if split not in ('train','val','test') or variant not in VARIANTS or distance not in (0,128,256):
        raise ValueError((split,variant,distance))
    return split+('' if variant=='orig' else '_'+variant)+('' if not distance else '_plus'+str(distance))+'.npz'


def load_panel(split, variant='orig', distance=0, root=None):
    with np.load((Path(root) if root else ROOT)/filename(split,variant,distance),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def load_text(split, root=None):
    with ((Path(root) if root else ROOT)/(split+'.jsonl')).open() as f:
        return [json.loads(line) for line in f]
