import numpy as np, pandas as pd, pickle, os, warnings; warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
HERE = os.path.dirname(os.path.abspath(__file__))
TR = pd.read_csv(HERE + '/../data/Training_labels_updated.csv'); COLS = [c for c in TR.columns if c != 'sample_id']
SIDS = list(TR.sample_id); Y = TR[COLS].values.astype(float); YD = dict(zip(SIDS, Y))
TIDS = list(pd.read_csv(HERE + '/../data/sample_submission.csv').sample_id)
X = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200]); LX = np.log10(X); DL = np.diff(LX)
def emd(y, p): return (np.abs(np.asarray(y)[..., :10] - np.asarray(p)[..., :10]) * DL).sum(-1)
def Fd(y, d): return np.interp(np.log10(d), LX, y)
def logit(p, c=1.0): p = np.clip(p, c, 100 - c) / 100; return np.log(p / (1 - p))
def sig(x): return 100 / (1 + np.exp(-x))
def mono(P): P = np.maximum.accumulate(np.clip(P, 0, 100), -1); P[..., -1] = 100; return P
# sites: same letter and id gap <= 12
_s = sorted(SIDS, key=lambda s: (s[0], int(s[1:]))); SITE = {}; g = 0
for a, b in zip([None] + _s[:-1], _s):
    if a is None or a[0] != b[0] or int(b[1:]) - int(a[1:]) > 12: g += 1
    SITE[b] = g
LK = np.arange(-7, 6.01, 0.5); KS = 2.0 ** LK   # heads: fraction finer than K pixels

def load(name, zoom=None, blocks=None, npc=None):
    E = pd.DataFrame(pickle.load(open(HERE + '/' + name, 'rb')))
    if zoom is not None: E = E[E.zoom == zoom]
    F = np.stack(E.f.values).astype(np.float32)
    if blocks is not None: F = np.concatenate([F[:, 1024 * b:1024 * (b + 1)] for b in blocks], 1)
    if npc and F.shape[1] > npc:
        from sklearn.decomposition import PCA
        A = StandardScaler().fit_transform(F); F = PCA(npc, random_state=0).fit_transform(A).astype(np.float32)
    return E.drop(columns='f').reset_index(drop=True), F

def train_mask(E):   # training rows: normal photos, and the full-res H374 through the train-like path
    return (~E.test.values) & ((E.down.values == 1.0) & (E.cam.values != 'Motorola Edge 60 Fusion') | (E.down.values == 2.5))

def fit_heads(E, F, idx, alpha, wrow=None):
    sc = StandardScaler().fit(F[idx]); A = sc.transform(F[idx]); ppm = E.ppm.values[idx]; ys = [YD[s] for s in E.sid.values[idx]]
    ms = []
    for K in KS:
        d = K / ppm; ok = d >= 0.002
        t = np.array([Fd(y, min(dd, 200)) if o else 0 for y, dd, o in zip(ys, d, ok)])
        ms.append(Ridge(alpha=alpha).fit(A[ok], logit(t[ok]), sample_weight=None if wrow is None else wrow[idx][ok]) if ok.sum() > 10 else None)
    return sc, ms

def pred_heads(model, F):
    sc, ms = model; A = sc.transform(F)
    return np.stack([m.predict(A) if m is not None else np.full(len(A), np.nan) for m in ms], 1)   # rows x heads (logit)

def default_w(lk): return np.ones_like(lk)

def assemble(ppm, H, wfun=default_w, lkmin=-7, lkmax=6, D=X):
    """ppm: per-row px/mm, H: rows x heads logits -> curve at D by weighted mean over rows (logit space)"""
    out = np.zeros(len(D))
    for j, d in enumerate(D):
        lk = np.log2(d * ppm); ok = (lk >= lkmin) & (lk <= lkmax)
        if d >= 200 or ok.sum() == 0: out[j] = 100 if d >= 20 else 0; continue
        v = np.array([np.interp(l, LK, h) for l, h in zip(lk[ok], H[ok])]); w = wfun(lk[ok])
        out[j] = sig(np.nansum(v * w) / np.sum(w[~np.isnan(v)]))
    return out

def rowweights(E):   # every sample counts the same
    k = E.sid.values + '|' + E.rung.astype(str).values; c = pd.Series(k).map(pd.Series(k).value_counts()).values
    return 1.0 / c

def cv(E, F, alpha=100.0, wfun=default_w, rungs=None, lkmin=-7, lkmax=6, cam_tr=None, cam_te=None, ret_heads=False):
    tm = train_mask(E); W = rowweights(E); P = {}; HH = {}
    for st in sorted(set(SITE.values())):
        hold = [s for s in SIDS if SITE[s] == st]; inh = E.sid.isin(hold).values
        itr = np.where(tm & ~inh & (True if cam_tr is None else E.cam.values == cam_tr))[0]
        m = fit_heads(E, F, itr, alpha, W)
        for s in hold:
            ite = np.where(tm & (E.sid.values == s) & (True if cam_te is None else E.cam.values == cam_te) & (True if rungs is None else E.rung.isin(rungs).values))[0]
            if len(ite) == 0: continue
            H = pred_heads(m, F[ite]); HH[s] = (E.ppm.values[ite], H); P[s] = assemble(E.ppm.values[ite], H, wfun, lkmin, lkmax)
    ids = [s for s in SIDS if s in P]; PM = mono(np.stack([P[s] for s in ids])); e = emd(np.stack([YD[s] for s in ids]), PM)
    return (e, ids, PM, HH) if ret_heads else (e, ids, PM)

def head_err(HH):
    """per-head abs error (in %) pooled over CV rows"""
    num = np.zeros(len(KS)); den = np.zeros(len(KS))
    for s, (ppm, H) in HH.items():
        for r in range(len(ppm)):
            d = KS / ppm[r]; ok = (d >= 0.002) & (d <= 200) & ~np.isnan(H[r])
            t = np.array([Fd(YD[s], dd) for dd in np.clip(d, 0.002, 200)])
            num[ok] += np.abs(sig(H[r][ok]) - t[ok]) / len(ppm); den[ok] += 1 / len(ppm)
    return num / np.maximum(den, 1e-9)
