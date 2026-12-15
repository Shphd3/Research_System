"""Publish figure data and both conditional denominators for the frozen run."""

import csv
from collections import defaultdict
import shutil

from render import OUT, PANEL, SITES, read


def save(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    hist=read('activation_frequency.csv')
    totals=defaultdict(int)
    fields=('layer','site','split','scope','pc','activation_bin')
    key=lambda row: tuple(row[name] for name in fields)
    for row in hist:
        totals[key(row)] += int(row['count'])
    augmented=[]
    for row in hist:
        total=totals[key(row)]
        augmented.append(dict(row,activation_bin_total=total,
                              frequency_bin_fraction_of_activation_bin=int(row['count'])/total if total else None))
    for name in ('pca_spectrum.csv','receipt.json'):
        shutil.copy2(PANEL/name,OUT/name)
    save(OUT/'activation_frequency.csv',augmented)

    stats=defaultdict(lambda:[0,0,0.])
    for row in hist:
        name=tuple(row[k] for k in ('layer','site','split','scope','pc','frequency_bin'))
        count=int(row['count'])
        stats[name][0]+=count
        stats[name][2]+=count*float(row['mean_z_squared'] or 0)
        if int(row['activation_order_high_to_low'])<=2:
            stats[name][1]+=count
    energy_totals=defaultdict(float)
    population_totals=defaultdict(int)
    for name,(n,_,energy) in stats.items():
        energy_totals[name[:-1]]+=energy
        population_totals[name[:-1]]+=n
    output=[]
    for (layer,site,split,scope,pc,band),(n,n_strong,energy) in stats.items():
        measurement=(layer,site,split,scope,pc)
        output.append(dict(layer=layer,site=site,split=split,scope=scope,pc=pc,frequency_bin=band,
                           tokens=n,strong_tokens=n_strong,strong_rate=n_strong/n if n else None,
                           token_share=n/population_totals[measurement],
                           projected_energy_share=energy/energy_totals[measurement]))
    save(OUT/'strong_activation_check.csv',output)
    for i in (3,11,23):
        for site in SITES:
            export=[r for r in augmented if r['split']=='pooled' and r['scope']=='all'
                    and r['site']==site and int(r['layer'])==i]
            save(OUT/f'L{i:02d}_{site}.csv',export)


if __name__ == '__main__':
    main()
