"""Figures for README.md (own predictions and public-LB history only; no competition photos or labels).
python pipeline/make_figures.py
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BG, FG, GRID = '#0f1720', '#e6edf3', '#2a3644'
ACC = ['#4cc9f0', '#f72585', '#b8f35c', '#ffd166', '#a78bfa', '#ff9f1c', '#2ec4b6', '#e76f51', '#9ad1ff', '#ff6bcb']
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'text.color': FG,
                     'axes.labelcolor': FG, 'xtick.color': FG, 'ytick.color': FG, 'axes.edgecolor': GRID,
                     'font.size': 11, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6})

# 1. public vs private score per submission (private revealed after the deadline; lower is better)
hist = [('v13a\nlearned', 35.11, 68.98), ('v20\nSAM sands', 16.65, 17.53), ('v22', 14.67, 18.86), ('v24', 15.06, 15.26),
        ('v27', 13.25, 20.76), ('v32', 12.03, 21.68), ('v35\nsand >=2mm', 11.80, 21.11), ('v37\nfloors', 11.80, 17.52),
        ('v38\nLidl counts', 11.80, 15.08), ('v40\nF20=70', 11.80, 15.59), ('v44', 11.80, 15.30)]
fig, ax = plt.subplots(figsize=(10, 4.4))
x = np.arange(len(hist))
ax.plot(x, [h[1] for h in hist], color=ACC[0], lw=2.5, marker='o', ms=7, label='public (3 soils)')
ax.plot(x, [h[2] for h in hist], color=ACC[1], lw=2.5, marker='s', ms=7, label='private (7 soils, decides the ranking)')
for i, h in enumerate(hist):
    ax.annotate(f'{h[1]:.1f}', (i, h[1]), textcoords='offset points', xytext=(0, -16), ha='center', color=ACC[0], fontsize=8.5)
    ax.annotate(f'{h[2]:.1f}', (i, h[2]), textcoords='offset points', xytext=(0, 9), ha='center', color=ACC[1], fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([h[0] for h in hist], fontsize=8.5)
ax.set_ylabel('log-weighted EMD (lower = better)'); ax.set_ylim(5, 78); ax.legend(frameon=False, fontsize=9.5, loc='upper right')
ax.set_title('Public score saturated at 11.80; the private score kept moving', loc='left', fontweight='bold')
fig.tight_layout(); fig.savefig('assets/score_history.png', dpi=160); plt.close(fig)

# 2. final predicted grading curves (submission_v40)
sub = pd.read_csv('submissions/submission_v40.csv').set_index('sample_id')
sizes = np.array([float(c) for c in sub.columns])
fig, ax = plt.subplots(figsize=(11, 5))
names = {'HPC_Muenster_BS6_9_0-10m': 'Muenster (gravel)', 'HPC_Testfeld Lidl WHV': 'Lidl (crushed base course)',
         'HPC_Audorfring': 'Audorfring (silty)'}
for i, (sid, row) in enumerate(sub.iterrows()):
    lab = names.get(sid, sid.replace('HPC_', ''))
    ls = '-' if sid in names else '--'
    ax.plot(sizes, row.values, ls, color=ACC[i], lw=2.2 if sid in names else 1.6, label=lab)
ax.set_xscale('log'); ax.set_xlabel('grain size (mm)'); ax.set_ylabel('% finer by mass'); ax.set_ylim(-2, 102)
ax.legend(fontsize=9, frameon=False, loc='center left', bbox_to_anchor=(1.01, .5))
ax.set_title('Predicted grading curves of the 10 test soils (final submission)', loc='left', fontweight='bold')
fig.tight_layout(); fig.savefig('assets/predicted_curves.png', dpi=160); plt.close(fig)

# 3. what each experiment did on the public LB (delta vs v32 = 12.03)
exps = [('SAM sands < 2 mm native-res (v34)', 18.66), ('Audorfring as clay clods (v21)', 37.16),
        ('Muenster F(20) from 150 mm counts (v39)', 14.46), ('sand scale 0.75 (v24)', 15.06),
        ('tail k 1.1 (v33)', 12.38), ('baseline v32', 12.03), ('+ sand >= 2 mm quality masks (v35)', 11.80)]
exps.sort(key=lambda e: -e[1])
fig, ax = plt.subplots(figsize=(9, 3.8))
cols = [ACC[1] if v > 12.03 else ACC[2] for _, v in exps]
ax.barh([e[0] for e in exps], [e[1] for e in exps], color=cols)
ax.axvline(12.03, color=FG, lw=1, ls=':')
for i, (_, v) in enumerate(exps): ax.text(v + .3, i, f'{v:.2f}', va='center', fontsize=9.5)
ax.set_xlabel('public score'); ax.grid(axis='y', visible=False); ax.set_xlim(0, 42)
ax.set_title('Ablations: what helped (green) and what hurt (pink)', loc='left', fontweight='bold')
fig.tight_layout(); fig.savefig('assets/ablations.png', dpi=160); plt.close(fig)
print('ok')
