"""Render one standalone plot for each layer and representation site."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PANEL = Path('/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca')
OUT = ROOT / 'research/small-model-moe/main/explore/1208_token_frequency_pca/figures'
SITES = {'attention_out': 'Attention output', 'mlp_in': 'MLP input'}
BLUE, INK, GREY = '#236091', '#20242b', '#707784'


def read(name):
    with (PANEL / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    hist = [r for r in read('activation_frequency.csv') if r['scope'] == 'all' and r['split'] == 'pooled']
    pca = {(int(r['layer']),r['site'],int(r['pc'])):r for r in read('pca_spectrum.csv')}
    cmap = LinearSegmentedColormap.from_list('frequency', ['#f8fbfd','#8cb1ca',BLUE,'#143b62'])
    OUT.mkdir(parents=True,exist_ok=True)
    for layer, depth in [(3,'Early'),(11,'Middle'),(23,'Deep')]:
        for site,name in SITES.items():
            rows = [r for r in hist if int(r['layer']) == layer and r['site'] == site]
            bands = list(dict.fromkeys(r['frequency_bin'] for r in rows))
            labels = [r['activation_bin'] for r in sorted(
                (r for r in rows if r['frequency_bin']==bands[0] and r['pc']=='1'),
                key=lambda r:int(r['activation_order_high_to_low']))]
            lookup = {(int(r['pc']),r['frequency_bin'],r['activation_bin']):r for r in rows}
            assert len(rows)==len(lookup)==5*len(bands)*len(labels)
            matrix = []
            y_labels = []
            for pc in range(1,6):
                for band in bands:
                    subset = [lookup[pc,band,label] for label in labels]
                    assert sum(int(row['count']) for row in subset)==int(subset[0]['tokens'])
                    matrix.append([float(row['fraction']) if row['fraction'] else np.nan for row in subset])
                    y_labels.append(f'{band:>9}  ·  {int(subset[0]["tokens"]):,}')
            matrix = np.array(matrix)
            fig, ax = plt.subplots(figsize=(9.2,10.9),layout='constrained')
            fig.get_layout_engine().set(h_pad=.12, w_pad=.10)
            variance = sum(float(pca[layer,site,pc]['explained_variance']) for pc in range(1,6))
            title = f'{name} · L{layer:02d} ({depth.lower()})'
            fig.suptitle(title, fontsize=16,weight='semibold')
            ax.set_title(f'Qwen3.5-2B-Base · token-frequency bins × PCA activation magnitude\n'
                         f'Top 5 PCs explain {variance:.1%} of discovery-set variance',
                         loc='left',color=GREY,fontsize=9,pad=12,linespacing=1.5)
            mesh = ax.pcolormesh(matrix,cmap=cmap,norm=PowerNorm(.70,vmin=0,vmax=1),edgecolors='white',linewidth=.38)
            for i,j in np.ndindex(matrix.shape):
                value=matrix[i,j]
                label=('<0.1%' if 0 < value < .0005 else f'{value:.1%}') if np.isfinite(value) else '—'
                ax.text(j+.5,i+.5,label,ha='center',va='center',fontsize=7.6,
                        color='white' if value>.45 else INK)
            for pc in range(1,6):
                y0=(pc-1)*len(bands)
                if y0:
                    ax.axhline(y0,color=GREY,lw=.85)
                explained=float(pca[layer,site,pc]['explained_variance'])
                ax.annotate(f'PC {pc}\n{explained:.1%}',(len(labels),y0+len(bands)/2),xytext=(10,0),
                            textcoords='offset points',va='center',ha='left',fontsize=8.5,color=INK)
            ax.set(xlim=(0,len(labels)),ylim=(len(matrix),0),
                   xticks=np.arange(len(labels))+.5,xticklabels=labels,
                   yticks=np.arange(len(matrix))+.5,yticklabels=y_labels,
                   xlabel='Absolute PCA score / discovery-set SD   (strong → weak)',
                   ylabel='Discovery-set token count bin · held-out token positions')
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            bar=fig.colorbar(mesh,ax=ax,location='bottom',shrink=.57,pad=.035,aspect=30,ticks=[0,.10,.25,.50,.75,1])
            bar.solids.set_rasterized(False)
            bar.ax.xaxis.set_major_formatter(PercentFormatter(1))
            fig.supxlabel('Cell color = share of token positions within the row', fontsize=9)
            name_out=OUT/f'L{layer:02d}_{site}'
            fig.savefig(name_out.with_suffix('.pdf'),metadata={'Title':title})
            fig.savefig(name_out.with_suffix('.png'),dpi=350,facecolor='white')
            plt.close(fig)


if __name__ == '__main__':
    main()
