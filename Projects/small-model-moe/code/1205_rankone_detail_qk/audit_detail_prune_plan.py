"""Propose confirmatory ablations from conservative 5B loss bounds."""
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
phase=sys.argv[2]
layer=json.loads((root/"layer.json").read_text())["summary"]

def safe(readout):
    return all(readout[metric]["ci95"][1] <= limit
               for metric,limit in (("overall",.001),("SAE_D01",.002)))

candidates=[i for i in range(2,6) if not safe(layer[f"branch:{i}"]) and not safe(layer[f"query:{i}"])]
if phase=="leaf":
    for i in candidates:
        for e in range(4):
            print(f"leaf:{i}:{e}")
else:
    if phase!="joint":
        raise ValueError(phase)
    leaves=json.loads((root/"leaf.json").read_text())["summary"] if candidates else {}
    limits = (.001, .002)
    axes = ("overall", "SAE_D01")
    def price(readout):
        return tuple(max(0.,readout[m]["ci95"][1]) for m in axes)

    options={}
    for i in range(2,6):
        if safe(layer[f"branch:{i}"]):
            options[f"branch:{i}"]=layer[f"branch:{i}"]
        elif safe(layer[f"query:{i}"]):
            options[f"query:{i}"]=layer[f"query:{i}"]
        else:
            for e in range(4):
                name=f"leaf:{i}:{e}"
                if safe(leaves[name]):
                    options[name]=leaves[name]
    selected=[]
    used=[0.,0.]
    def priority(name):
        cost=max(x/y for x,y in zip(price(options[name]),limits))
        saving=12 if name.startswith("branch") else 4 if name.startswith("query") else 1
        return cost/saving,name
    for name in sorted(options,key=priority):
        total=[x+y for x,y in zip(used,price(options[name]))]
        if all(x<=y for x,y in zip(total,limits)):
            selected.append(name)
            used=total

    arms=[]
    for i in range(2,6):
        leaf=[x.rsplit(":",1)[1] for x in selected if x.startswith(f"leaf:{i}:")]
        if leaf:
            arms.append(f"leaf:{i}:{','.join(leaf[:3])}")
        else:
            arms.extend(x for x in selected if x in (f"branch:{i}",f"query:{i}"))
    print("+".join(arms))
