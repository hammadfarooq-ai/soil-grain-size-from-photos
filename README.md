<div align="center">

# 🪨 Soil Grain Size from Photos

**Measuring grains instead of learning from 24 soils.**
A physics-first solution to the Kaggle community competition
[*Predicting Soil Grain Size Distributions from Images*](https://www.kaggle.com/competitions/soil-grain-size-from-photos).

![metric](https://img.shields.io/badge/metric-log--weighted%20EMD-4cc9f0?style=flat-square)
![public](https://img.shields.io/badge/public-11.80-b8f35c?style=flat-square)
![private](https://img.shields.io/badge/private%20(best%20of%20mine)-15.08-f72585?style=flat-square)
![baseline](https://img.shields.io/badge/learned%20model%20private-68.98-lightgrey?style=flat-square)
![python](https://img.shields.io/badge/python-3.11+-3776ab?style=flat-square)
![license](https://img.shields.io/badge/license-MIT-green?style=flat-square)

</div>

---

## TL;DR

* **Task:** from 1–5 phone photos of a soil surface, predict the cumulative grain-size curve (% finer than 11 sieve sizes, 0.002 → 200 mm). Score = log-weighted Earth Mover's Distance to the lab sieve curve.
* **Why it is hard:** only **24 labelled training soils**; training photos come from Motorola/Samsung phones downscaled to ≈4.6 px/mm, test photos are iPhone 14/16 at 14–20 px/mm; the test set contains **sands, silt and cobbles** that the training set barely covers.
* **What worked:** stop *learning* the curve and **measure** it — SAM (Segment Anything) per-grain masks, area ≈ mass fraction, plus a log-normal tail for what the photo cannot resolve, plus calibrated manual point counts for the one gravel soil SAM cannot measure.
* **Result:** learned model (DINOv2 / texture features + ridge) → **68.98 private**; this pipeline → **15.08 private** (best variant), a **4.6× reduction**.

![score history](assets/score_history.png)

> **Honest reading of the chart.** The public leaderboard only contains 3 of the 10 test soils and flat-lined at 11.80 from `v35` on, so it carried no information for the last ~10 variants. The private score (7 soils) moved a lot; the variants I tuned hardest against the public soils (`v27`–`v35`) were **worse** on private than earlier simpler ones. The biggest late gain (`v35` 21.1 → `v38` 15.1) came from a measurement-based correction of a soil that is *not* on the public board.

---

## The problem in one picture

![predicted curves](assets/predicted_curves.png)

*Predicted curves of the 10 test soils (`submissions/submission_v40.csv`). Six clean sands (dashed) sit in a narrow 0.1–2 mm band, Audorfring is a silty soil, Muenster is washed gravel, Lidl is a crushed base-course with a fine matrix hidden between the stones.* Because the metric integrates over log-size, an error of 1 point at every size costs ≈ 5 EMD, and the two coarse soils dominate the total.

---

## Approach

```mermaid
flowchart LR
    A[Phone photos<br/>iPhone 14 / 16] --> B[prep.py<br/>tray crop · px/mm scale<br/>train-like degradation]
    B --> C[SAM ViT-H automatic masks<br/>pyramid rungs + tiles<br/>Kaggle GPU kernels]
    C --> D[area-weighted size densities<br/>C&#40;d&#41; = area fraction of grains ≥ d]
    D --> E1[Sands: probit / log-normal fit<br/>slope clipped, tail multiplier k]
    D --> E2[Gravel: SAM curve + train-gravel<br/>tail ratios]
    F[Manual point counts<br/>50 mm window · calibrated<br/>on train gravels] --> E3[Lidl row]
    E1 --> G[build*.py · floor.py<br/>monotone curves, fines floors]
    E2 --> G
    E3 --> G
    G --> H[submission.csv]
```

1. **Normalise physical scale.** Every photo is converted to px/mm from the camera table and the real file width, the tray is trimmed, and training photos are degraded to look like the competition's (downscale + JPEG).
2. **Measure, don't regress.** SAM ViT-H runs on a pyramid of rungs and tiles (hours on Kaggle GPUs). For each size *d*, the area fraction of masks ≥ *d* approximates the mass fraction coarser than *d*.
3. **Sands (6 of 10 soils).** Fit a probit/log-normal to SAM's 0.71–2 mm points, clip the slope, scale the sub-0.7 mm tail with a multiplier *k*, take ≥ 2 mm fractions straight from quality-first masks, and apply small fines floors learned from the training sands.
4. **Gravels.** Normalised SAM curve blended with train-gravel tail ratios.
5. **Lidl.** SAM cannot see the fine matrix of a dusty crushed aggregate (it rated washed Muenster *finer* than Lidl). I counted 108 random points on the photos (50 mm window, circles at 2 / 6.3 / 20 mm), calibrated the counting blind on three training gravels with known sieve curves, and converted counts to a curve with train-gravel fine-tail ratios (bootstrap-checked).

### What each experiment did on the public board

![ablations](assets/ablations.png)

| Idea | Outcome |
|---|---|
| DINOv2 / handcrafted texture + ridge, multi-scale heads | site-grouped CV EMD ≈ 44, cross-camera 60–85; **private 68.98** — does not transfer to iPhone photos |
| SAM per-grain measurement (sands + coarse rows) | public 35 → 12; the single biggest step |
| Native-resolution SAM for sands < 2 mm | worse (18.7 public): photos cannot resolve grains below ≈ 0.25 mm, effective resolution ≈ half the nominal px/mm (image autocorrelation ≈ 2.7 px for every phone) |
| LoG blobs / morphological granulometry | respond to texture and illumination, not grain size |
| Resolution extrapolation of stereology (Kaggle CPU kernel `k_res_0`) | measured % < 0.63 mm is non-monotone in px/mm → no trend to extrapolate; right ordering, wrong level |
| 150 mm-window point counts for Muenster | public 11.80 → 14.46: zoomed-out windows make pebbles look smaller |
| Calibrated 50 mm point counts for Lidl | **private 21.1 → 15.1** (`v35` → `v38`) |

Full lab notebook with every decision and number: [`docs/HANDOFF.md`](docs/HANDOFF.md).

---

## Results

| Submission | What it is | Public | Private |
|---|---|---:|---:|
| `v13a` | DINOv2/texture ridge (learned) | 35.11 | 68.98 |
| `v20` | + SAM sands, log-normal | 16.65 | 17.53 |
| `v24` | sand scale 0.75 | 15.06 | 15.26 |
| `v32` | SAM coarse rows + tail *k* = 1.2 | 12.03 | 21.68 |
| `v35` | + sand ≥ 2 mm from quality masks | 11.80 | 21.11 |
| `v37` | + sand fines floors | 11.80 | 17.52 |
| **`v38`** | + Lidl row from calibrated point counts | **11.80** | **15.08** |
| `v40` | `v38` with Lidl F(20) hedged 77 → 70 | 11.80 | 15.59 |
| `v44` | Lidl F(20) = 74 | 11.80 | 15.30 |

My planned final picks, chosen *before* the private scores were visible, were `v40` (best estimate) and `v37` (independent hedge); `v38` turned out to be the best of the family. The Lidl 20 mm fraction was the least certain number in the whole pipeline, and the private score says the counted value (77) was closer than the hedge (70) — a useful, honest calibration lesson.

### Things I deliberately did **not** do
* **No leaderboard probing / label reconstruction.** The metric is a separable sum, so repeated submissions can recover the public answers exactly; the host calls this misuse and the top of the public board is full of it. Public scores were used only to compare model variants.
* **No use of GRAI3 / digitised published sieve curves** of the test samples. Those are effectively test labels; the host ruled them ineligible for prizes.
* **No competition data in this repo** (see below).

---

## Repository layout

```
.
├── README.md
├── LICENSE                 MIT
├── assets/                 figures used in this README
├── docs/HANDOFF.md         full lab notebook: results table, failures, decisions
├── pipeline/               the final pipeline (prep → SAM → build → floors → submission)
│   ├── prep.py  samlib*.py  seg5*.py  stitch.py        data prep + SAM tooling
│   ├── build1-5.py  floor.py                           sand / gravel curve builders
│   ├── lidl.py  muenster.py  pointcount*.py  pc/*.csv  manual point counts + labels
│   ├── res_extrap.py                                   resolution-extrapolation test
│   └── make_figures.py                                 regenerates assets/*.png
├── kaggle_kernels/         Kaggle GPU/CPU kernel sources (SAM, DINOv2, segmentation…)
├── submissions/            every submission CSV (v1 … v44) — predictions only
└── early_experiments/      first-phase learned models (CV, ensembles, VLM, DINO) kept for the record
```

## Reproduce

The competition photos are **not** included (the data is licensed for the competition only). Download them with the Kaggle CLI and unpack to `data/raw/`:

```bash
pip install -r requirements.txt
kaggle competitions download -c soil-grain-size-from-photos -p data/raw   # accept the rules first
```

Final submission, as built for the leaderboard (SAM outputs come from the Kaggle kernels in `kaggle_kernels/`):

```bash
python pipeline/build3.py 1.4 1.2 submissions/submission_v32.csv
python pipeline/build5.py submissions/submission_v32.csv submissions/submission_v35.csv
python pipeline/floor.py submissions/submission_v36.csv submissions/submission_v37.csv 1.0 3.0
python pipeline/lidl.py  submissions/submission_v37.csv submissions/submission_v38.csv 0.333
python pipeline/make_figures.py
```

SAM weights (ViT-H) are downloaded by the kernels from the official release; the SAM runs took roughly 5 GPU-hours on Kaggle.

## Lessons

1. With 24 training soils and a camera shift, **physics beat learning** by a wide margin — measure what the pixels show, model only what they cannot.
2. **A public leaderboard of 3 soils is a trap.** I should have stopped tuning at `v24`/`v32` and invested earlier in independent evidence for the private soils.
3. **Know the resolution limit.** Autocorrelation showed the phones effectively resolve ≈ 0.25 mm; everything finer must stay a model, with honest uncertainty.
4. **Calibrate manual measurements blind** on labelled look-alikes (here: three training gravels) before trusting them on the target.

## License & acknowledgements

Code: MIT (see `LICENSE`). Competition data and labels belong to the host and are not redistributed.
Thanks to the host of the *Geotechnical Resilience Project* community competition, and to Meta AI for Segment Anything.
