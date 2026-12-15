"""Check the four final paper figures and reaggregate their direct CSV values."""
import csv
import hashlib
import json
import re

import numpy as np
from PIL import Image

from cluster_config import CODE, FIGURES, RUN

STEMS=('01_within_cluster_low_rank','02_cluster_independence',
       '03_cluster_frequency_distribution','04_attention_score_comparison')


def rows(name):
    with (FIGURES/name).open(newline='') as f:
        return list(csv.DictReader(f))


def check_tables():
    rates=rows('03_cluster_frequency_distribution.csv')
    for fit in rows('03_frequency_fits.csv'):
        same=[r for r in rates if (r['groups'],r['definition'])==(fit['groups'],fit['definition'])]
        assert len(same)==int(fit['groups'])
        held,z,e=np.array([[float(r[k]) for r in same] for k in ('heldout_rate','zipf_p','exp_p')])
        nll=lambda q: -(held*np.log(q)+(1-held)*np.log1p(-q)).mean()
        assert np.isclose(nll(z)-nll(e),float(fit['delta_nll']),atol=1e-12)
        assert np.isclose(float(same[0]['zipf_p']),float(fit['zipf_amplitude']))
        assert np.isclose(sum(float(r['pooled_specialized_energy_share']) for r in same),1,atol=2e-14)
        assert np.all(np.diff([int(r['build_hits']) for r in same])<=0)
    pair=rows('02_cluster_independence.csv')
    assert len(pair)==3*(28+496)
    for r in pair:
        p,q,j,e,lift,phi=(float(r[k]) for k in ('p_a','p_b','joint','independent_joint','lift','phi'))
        assert np.isclose(e,p*q,atol=1e-12)
        if e>0:
            assert np.isclose(lift,j/e,atol=1e-12)
        if e*(1-p)*(1-q)>0:
            assert np.isclose(phi,(j-e)/np.sqrt(e*(1-p)*(1-q)),atol=1e-12)
    return dict(frequency_rows=len(rates),pair_rows=len(pair))


def check_figures():
    checks={}
    for stem in STEMS:
        pdf=FIGURES/f'{stem}.pdf'
        png=FIGURES/f'{stem}.png'
        data=pdf.read_bytes()
        assert len(re.findall(rb'/Type\s*/Page\b',data))==1 and b'/FontFile2' in data and b'/Subtype /Image' not in data, pdf
        with Image.open(png) as im:
            dpi=im.info['dpi']
            assert all(abs(i-350)<.02 for i in dpi)
            checks[stem]=dict(pixels=im.size,dpi=dpi,pages=1,embedded_font=True,raster_objects=False)
            im.verify()
        assert (FIGURES/f'{stem}.csv').is_file()
    assert {x.stem for x in FIGURES.glob('*.pdf')}==set(STEMS)
    assert {x.stem for x in FIGURES.glob('*.png')}==set(STEMS)
    return checks


if __name__=='__main__':
    decay=check_tables()
    plots=check_figures()
    files=[*CODE.glob('*.py'),*FIGURES.glob('*')]
    receipt=dict(figures=plots,checks=decay,
                 assets={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files
                         if f.is_file() and f.name!='verification.json'})
    (FIGURES/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (RUN/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(figures=plots,**decay),indent=2))
