"""Draw results.png and control.png from results_all.csv (output of official_baselines.py)."""
import pandas as pd
import matplotlib.pyplot as plt

res = pd.read_csv('results_all.csv')
mean = 100 * res.groupby(['dataset', 'shift', 'model'])['acc'].mean().unstack().groupby('shift').mean()
INK, MUTED = '#191919', '#666666'
STYLE = {'gp_shift': ('#257de0', 'gp_shift: curves that arrive early or late'),
         'forest': ('#9c9c9c', 'random forest (reference)'),
         'gp': ('#00b894', 'gp: curves, always on time'),
         'official': ('#f2a600', 'official: Prior Labs random tables, same data format'),
         'gp_hard': ('#f47230', 'gp_hard: on time, but as hard as gp_shift')}
plt.rcParams.update({'font.size': 12, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})

def draw(names, title, file):
    fig, ax = plt.subplots(figsize=(10, 5.8))
    x = 100 * mean.index
    for name in names:
        color, label = STYLE[name]
        ax.plot(x, mean[name], color=color, lw=2, marker='o', ms=8, mec='white', mew=1.5, label=label,
                zorder=3 if name == 'gp_shift' else 2, solid_capstyle='round')
        ax.annotate(f'{mean[name].iloc[0]:.1f}%', (x[0], mean[name].iloc[0]), xytext=(-10, 0), textcoords='offset points', ha='right', va='center')
    ax.set(xlim=(-2.5, 26.5), ylim=(55, 92), xlabel='Maximum shift added to the real series (% of their length)', ylabel='Mean accuracy (%), 16 UCR datasets')
    ax.grid(axis='y', color='#e6e6e6', lw=1); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
    ax.set_title(title, loc='left', fontsize=15, pad=14)
    ax.legend(frameon=False, loc='upper right')
    plt.tight_layout(); plt.savefig(file, dpi=150, facecolor='white'); plt.close(fig)

draw(['gp_shift', 'forest', 'gp', 'official'], 'Same amount of training data, different synthetic worlds', 'results.png')
draw(['gp_shift', 'gp', 'gp_hard'], 'A harder world is not enough: the late signals matter', 'control.png')
