"""Point-count mosaics with a large field (for cobbles). Image is padded so points cover the whole photo.
python pipeline/pointcount_big.py <name-substring> <n_points> <seed> <outprefix> [field_mm=150]
Circles: 2 (red), 6.3 (yellow), 20 (blue), 63 (green) mm diameter around the point."""
import sys, glob, numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps
sub, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
FIELD = float(sys.argv[5]) if len(sys.argv) > 5 else 150; PPM = 13.942; T = 400; S = T / FIELD
ps = sorted(p for p in glob.glob('data/raw/Test_All_Photos/Test_All_Photos/*') if sub in p)
ims = [np.asarray(ImageOps.exif_transpose(Image.open(p)).convert('RGB')) for p in ps]
half = int(FIELD / 2 * PPM); rng = np.random.default_rng(seed); pts = []; tiles = []
while len(pts) < n:
    k = rng.integers(len(ims)); a = ims[k]; H, W = a.shape[:2]
    y, x = rng.integers(0, H), rng.integers(0, W)
    if a[max(0, y - 15):y + 15, max(0, x - 15):x + 15].mean() < 60: continue        # tray wall
    c = np.pad(a, ((half, half), (half, half), (0, 0)))[y:y + 2 * half, x:x + 2 * half]
    t = cv2.resize(c, (T, T), interpolation=cv2.INTER_AREA).copy(); m = T // 2
    for d, col in [(2, (255, 0, 0)), (6.3, (255, 200, 0)), (20, (0, 160, 255)), (63, (0, 230, 0))]:
        cv2.circle(t, (m, m), max(2, int(round(d / 2 * S))), col, 1, cv2.LINE_AA)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        cv2.line(t, (m + 4 * dx, m + 4 * dy), (m + 16 * dx, m + 16 * dy), (255, 0, 0), 1)
    cv2.putText(t, str(len(pts) + 1), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    pts.append((len(pts) + 1, ps[k].split('(')[-1][0], x, y)); tiles.append(t)
pd.DataFrame(pts, columns=['i', 'photo', 'x', 'y']).to_csv(out + '_pts.csv', index=False)
for j in range(0, n, 9):
    g = tiles[j:j + 9]; g += [np.zeros_like(tiles[0])] * (9 - len(g))
    Image.fromarray(np.vstack([np.hstack([np.pad(t, ((2, 2), (2, 2), (0, 0))) for t in g[r * 3:r * 3 + 3]]) for r in range(3)])).save(f'{out}_{j // 9 + 1}.jpg', quality=88)
