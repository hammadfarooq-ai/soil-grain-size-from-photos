
# ---------------- pixel-space DINOv2 features ----------------
import torch, timm, time, pickle
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print(dev, flush=True)
net = timm.create_model('vit_large_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval().to(dev)
if dev == 'cuda': net = net.half()
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
T = 224; NC = 16

def crops(b, zoom, rng):
    c = T // zoom; H, W = b.shape[:2]
    if H < c or W < c:
        ph, pw = max(0, c - H), max(0, c - W)
        b = cv2.copyMakeBorder(b, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_REFLECT_101 if min(H, W) > 1 else cv2.BORDER_REPLICATE)
        H, W = b.shape[:2]
    n = int(min(NC, max(4, np.ceil(H * W / (c * c) * 2))))
    ys = rng.integers(0, H - c + 1, n); xs = rng.integers(0, W - c + 1, n)
    out = []
    for y, x in zip(ys, xs):
        t = b[y:y + c, x:x + c]
        t = np.rot90(t, rng.integers(0, 4))
        if rng.integers(0, 2): t = t[:, ::-1]
        t = np.ascontiguousarray(t)
        if zoom > 1: t = cv2.resize(t, (T, T), interpolation=cv2.INTER_CUBIC)
        out.append(t)
    return np.stack(out)

@torch.no_grad()
def embed(t):
    x = torch.from_numpy(((t.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2).copy()).to(dev)
    if dev == 'cuda': x = x.half()
    outs = []
    for i in range(0, len(x), 128):
        r = net.get_intermediate_layers(x[i:i + 128], n=[11, 17, 23], return_prefix_tokens=True, norm=True)
        outs.append(torch.cat([r[2][1][:, 0], r[2][0].mean(1), r[1][0].mean(1), r[0][0].mean(1)], 1).float())
    return torch.cat(outs).mean(0).cpu().numpy().astype(np.float16)

OUT = []; t0 = time.time(); rng = np.random.default_rng(0)
for i, p in enumerate(IMGS):
    sid = sid_of(p); test = 'Test' in p
    a0, ppm, cam, ppm0 = load_base(p)
    downs = [2.5, 1.0, 1.6, 4.0] if ppm0 > SHARP_PPM else [1.0]
    for dn in downs:
        a, ppm, cam, ppm0 = load_base(p, dn)
        for j, s in enumerate(RUNGS):
            if min(a.shape[:2]) * s < 24: break
            b = rung(a, s)
            for zoom in [1, 2]:
                OUT.append(dict(sid=sid, test=test, img=os.path.basename(p), cam=cam, down=dn, ppm=ppm * s, rung=j, zoom=zoom, f=embed(crops(b, zoom, rng))))
    if i % 10 == 0: print(i, round(time.time() - t0), len(OUT), flush=True)
pickle.dump(OUT, open('/kaggle/working/px1.pkl', 'wb')); print('done', round(time.time() - t0))
