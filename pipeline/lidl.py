"""Lidl row from manual point counts (pipeline/pc/lidl_labels.csv) + train-gravel fine-tail ratios.
python pipeline/lidl.py <in.csv> <out.csv> [void_weight=0.333] [F20_override]
Classes: F <2 mm, S 2-6.3, M 6.3-20, L >20, V dark interstice (void/shadow).
Calibration (blind, 45 pts on H368/H372/H181, pipeline/pc/tr_*): voids excluded -> F(2) 3 / F(6.3) 43 / F(20) 87;
voids as <2 mm -> 34 / 61 / 91; truth 30 / 60 / 90. Lidl fines are visible light dust and coarse zones look
segregated, so voids get weight w (default 1/3) as <2 mm instead of 1."""
import sys, numpy as np, pandas as pd
src, dst = sys.argv[1], sys.argv[2]; w = float(sys.argv[3]) if len(sys.argv) > 3 else 1 / 3
c = pd.read_csv('pipeline/pc/lidl_labels.csv').cls.value_counts()
n = c.F + c.S + c.M + c.L + w * c.V
F2 = 100 * (c.F + w * c.V) / n; F6 = F2 + 100 * c.S / n; F20 = F6 + 100 * c.M / n
Y = pd.read_csv('data/Training_labels_updated.csv').set_index('sample_id')
g = Y[(Y['2'] > 10) & (Y['2'] < 50)]; R = g.iloc[:, :6].div(g['2'], axis=0).median().values   # train gravel F(d)/F(2), d<2
if len(sys.argv) > 4: F20 = float(sys.argv[4])   # optional override (blend toward SAM/v13a ~59)
row = np.r_[R * F2, F2, F6, F20, 99.5, 100.0]
s = pd.read_csv(src); i = s.sample_id == 'HPC_Testfeld Lidl WHV'; s.loc[i, s.columns[1:]] = row.round(2); s.to_csv(dst, index=False)
print('counts', c.to_dict(), 'w', round(w, 3)); print('Lidl row', row.round(1).tolist())
