"""Muenster F(20) from manual point counts (pipeline/pc/mbig_labels.csv, 150 mm window via pipeline/pointcount_big.py).
python pipeline/muenster.py <in.csv> <out.csv> [void_weight=0.333]
Classes: M 6.3-20, L 20-63, X >63, V dark interstice (counted as < 6.3 mm with weight w), E excluded (ruler).
Count gives F(6.3) ~6, F(63) ~87 (both match v32), but F(20) ~53-56 vs v32's 32: only F(20) is replaced."""
import sys, numpy as np, pandas as pd
src, dst = sys.argv[1], sys.argv[2]; w = float(sys.argv[3]) if len(sys.argv) > 3 else 1 / 3
lab = {}
for c, ids in dict(M=[1,2,4,9,10,13,16,19,27,28,29,32,34,35,36,38,39,47,49,50,51,52,57,59,61,64,65,66,67,68,70],
                   L=[5,6,8,11,12,14,15,17,18,20,23,25,42,43,53,54,58,63,69,71],
                   X=[22,24,30,37,41,45,46,56], V=[3,7,21,26,31,33,40,48,55,60,62,72], E=[44]).items():
    for i in ids: lab[i] = c
assert sorted(lab) == list(range(1, 73))
P = pd.read_csv('pipeline/pc/mbig_pts.csv'); P['cls'] = P.i.map(lab); P.to_csv('pipeline/pc/mbig_labels.csv', index=False)
c = P.cls.value_counts(); n = c.M + c.L + c.X + w * c.V
F6, F20, F63 = 100 * w * c.V / n, 100 * (w * c.V + c.M) / n, 100 * (w * c.V + c.M + c.L) / n
print('counts', c.to_dict(), f'-> F(6.3) {F6:.1f}  F(20) {F20:.1f}  F(63) {F63:.1f}')
s = pd.read_csv(src); i = s.sample_id == 'HPC_Muenster_BS6_9_0-10m'
print('old row', s.loc[i, s.columns[1:]].values.round(1).tolist())
s.loc[i, '20'] = round((F20 + 100 * c.M / (c.M + c.L + c.X)) / 2, 2)   # mean of w and w=0 estimates
print('new row', s.loc[i, s.columns[1:]].values.round(1).tolist()); s.to_csv(dst, index=False)
