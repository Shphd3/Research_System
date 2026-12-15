"""Plot the first eight raw signed PCA projections, one plot per site and layer."""

import argparse
import csv
from collections import defaultdict
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from render import BLUE, GREY, INK, OUT, PANEL, SITES


def load(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def main(attention_input=False):
    folder = 'attention_input_signed_pc8' if attention_input else 'signed_pc8'
    sites = {'attention_in':'Attention input'} if attention_input else SITES
    source = PANEL / folder
    output = OUT / folder
    output.mkdir(parents=True, exist_ok=True)
    for name in ('signed_histogram.csv', 'signed_quantiles.csv', 'pca_spectrum.csv', 'receipt.json'):
        shutil.copy2(source / name, output / name)
    curves = defaultdict(list)
    for row in load(source / 'signed_histogram.csv'):
        if row['frequency_bin']=='All':
            curves[int(row['layer']),row['site'],int(row['pc'])].append(row)
    stats = {(int(r['layer']),r['site'],int(r['pc'])):r for r in load(source/'signed_quantiles.csv')
             if r['frequency_bin']=='All'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
                         'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'pdf.fonttype':42,'ps.fonttype':42})
    for layer, depth in [(3,'Early'),(11,'Middle'),(23,'Deep')]:
        for site, name in sites.items():
            fig, ax = plt.subplots(figsize=(8.3,5.7),layout='constrained')
            fig.get_layout_engine().set(h_pad=.13,w_pad=.12)
            title = f'{name} · L{layer:02d} ({depth.lower()})'
            fig.suptitle(title, fontsize=15, weight='semibold')
            ax.set_title('Qwen3.5-2B-Base · first 8 covariance directions · held-out positions',
                         loc='left',fontsize=9,color=GREY,pad=8)
            ticks, labels = [], []
            outside = 0.
            for pc in range(1,9):
                rows = sorted(curves[layer,site,pc],key=lambda r:int(r['bin_id']))
                meta = stats[layer,site,pc]
                bounds = np.array([float(r['left']) for r in rows] + [float(rows[-1]['right'])])
                density = np.array([float(row['density']) for row in rows])
                outside = max(outside,(int(meta['below_display'])+int(meta['above_display']))/int(meta['positions']))
                base = 8 - pc
                height = .81 * density / density.max()
                ax.stairs(height+base,bounds,baseline=base,fill=True,
                          facecolor='#d5e4ef',edgecolor=BLUE,lw=.9,zorder=3)
                median = float(meta['p50'])
                if bounds[0] < median < bounds[-1]:
                    ax.plot([median,median],[base,base+.16],color=INK,lw=1.2,zorder=4,solid_capstyle='round')
                labels.append(f"PC {pc}  ·  {float(meta['fit_variance_share']):.1%}")
                ticks.append(base+.19)
            ax.axvline(0,color=GREY,lw=.95,ls='--',zorder=5)
            ax.set(xlim=(bounds[0],bounds[-1]),ylim=(-.15,8),yticks=ticks,yticklabels=labels,
                   xlabel='Signed projection  (raw units)')
            ax.tick_params(axis='y',length=0,pad=8)
            ax.grid(axis='x',alpha=.23,color=GREY)
            for spine in ('top','right','left'):
                ax.spines[spine].set_visible(False)
            fig.supxlabel(f'Each ridge is scaled to its own peak · tick marks the median · at most {outside:.2%} outside display',
                          fontsize=8.4,color=GREY)
            target=output/f'L{layer:02d}_{site}_signed_pc8'
            fig.savefig(target.with_suffix('.pdf'),metadata={'Title':title})
            fig.savefig(target.with_suffix('.png'),dpi=350,facecolor='white')
            plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attention-input',action='store_true')
    main(parser.parse_args().attention_input)
