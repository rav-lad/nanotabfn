"""Draw results.png from results_with_control.csv (output of control_hard_gp.py)."""
import pandas as pd
import matplotlib.pyplot as plt

res = pd.read_csv('results_with_control.csv')
acc = res.groupby(['dataset', 'shift', 'model'])['acc'].mean().unstack()
mean = 100 * acc.groupby('shift').mean()
INK, MUTED = '#191919', '#666666'
STYLE = [('gp_shift', '#257de0', 'gp_shift: curves that arrive early or late'),
         ('forest', '#9c9c9c', 'random forest (reference)'),
         ('gp', '#00b894', 'gp: curves, always on time'),
         ('gp_hard', '#f47230', 'gp_hard: on time, but as hard as gp_shift')]
plt.rcParams.update({'font.size': 12, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
fig, ax = plt.subplots(figsize=(10, 5.8))
x = 100 * mean.index
for name, color, label in STYLE:
    ax.plot(x, mean[name], color=color, lw=2, marker='o', ms=8, mec='white', mew=1.5, label=label,
            zorder=3 if name == 'gp_shift' else 2, solid_capstyle='round')
for i, ha, dx in [(0, 'right', -10), (-1, 'left', 10)]:
    for name, dy in [('gp_shift', 4), ('gp_hard', -6)]:
        ax.annotate(f'{mean[name].iloc[i]:.1f}%', (x[i], mean[name].iloc[i]), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center')
ax.set(xlim=(-2.5, 27.5), ylim=(55, 90), xlabel='Maximum shift added to the real series (% of their length)', ylabel='Mean accuracy (%), 16 UCR datasets')
ax.grid(axis='y', color='#e6e6e6', lw=1); ax.set_axisbelow(True)
ax.spines[['top', 'right', 'left']].set_visible(False); ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
ax.set_title('Training on late signals helps, even when the real ones are on time', loc='left', fontsize=15, pad=14)
ax.legend(frameon=False, loc='upper right')
plt.tight_layout(); plt.savefig('results.png', dpi=150, facecolor='white')
