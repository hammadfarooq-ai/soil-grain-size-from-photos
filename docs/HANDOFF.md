# Soil grain size from photos: handoff (2026-10-17, updated after v35-v37)

Competition: https://www.kaggle.com/competitions/soil-grain-size-from-photos (deadline 2026-11-30, 5 submissions/day, Kaggle user `malikhammadfarooq`, CLI configured).
Metric: log-weighted EMD over 11 sieve sizes, lower is better. Final ranking = **private 7 soils only** (host, discussion 745120). Public = 3 fixed soils.

## Current best
- `submissions/submission_v37.csv`, public **11.80** (v35 = v36 = v37 = 11.80033). Rebuild: `python pipeline/build3.py 1.4 1.2 submissions/submission_v32.csv` -> `python pipeline/build5.py submissions/submission_v32.csv submissions/submission_v35.csv` -> v36 = v35 with Lidl row from v13a -> `python pipeline/floor.py submissions/submission_v36.csv submissions/submission_v37.csv 1.0 3.0`.
- Previous best `submissions/submission_v32.csv`, public 12.03.
- Public scores below ~6 are label probing (public answers reconstructed through repeated submissions; the host calls it misuse). Don't probe; compare model variants only.
- Public set (from ablations) = Audorfring + one of Muenster/Lidl + one sand. Private = 6 sands + the other coarse sample, so the sands decide the final rank.

## Pipeline (pipeline/)
- `prep.py`: file to sample-id mapping, px/mm, tray trim, train-like degradation, pyramid rungs.
- `samlib.py`, `samlib2.py`: SAM ViT-H automatic masks per pyramid rung/tile (outputs in `out_sam3/`, `out_sam4/`) -> area-weighted size densities, `coarser(d)` = area fraction of grains >= d (area fraction ~= mass fraction).
- `build1.py`: sand curve = SAM C(d) at 0.71..2 mm -> probit/lognormal fit (slope clipped 0.6..1.5) for d<2, SAM direct for d>=2. Gravel curve (Muenster/Lidl) = SAM normalised + train-gravel tail ratios. Audorfring row = old `submissions/submission_v13a.csv`.
- `build2.py`: `build(c, wg)`, c = sand size scale (1.0 best), wg = weight of SAM curve vs v13a for Muenster/Lidl.
- `build3.py wg k out`: + sand tail slope multiplier k below 0.71 mm.
- Kaggle GPU kernels: `k_px1` (DINOv2 features), `k_sam3_0/1` (SAM 384-px tiles, ~4.7 h), `k_sam4_0/1` (192-px tiles + per-mask colour/texture stats).

## Public results so far
| file | change | public |
|---|---|---|
| v13a | old learned model | 35.11 |
| v20 | sands from SAM + lognormal | 16.65 |
| v21 | Audorfring as clay clods | 37.16 (bad) |
| v23 | Audorfring coarser (SAM) | 26.13 (bad) |
| v22 | Muenster/Lidl wg 0.5 | 14.67 |
| v24 / v25 | sand scale 0.75 / 1.15 | 15.06 / 14.91 (keep 1.0) |
| v26 / v27 | wg 1.0 / 1.4 | 13.61 / 13.24 |
| v28 | wg 1.0, k 1.3 | 13.08 |
| v29 | wg 1.4, k 1.4 | 13.31 |
| v30 | wg 1.4, k 1.3 | 12.72 |
| v31 | wg 1.0, k 1.2 | 12.39 |
| **v32** | **wg 1.4, k 1.2** | **12.03** |
| v33 | wg 1.4, k 1.1 | 12.38 |
| v34 | sands <2 mm from native-res SAM 4x+8x stitched densities + lognormal fit (`pipeline/build4.py`) | 18.66 (bad: SAM at native res is coarse-biased, d50 ~0.6-0.9 mm, F(0.2) ~1-5 %) |
| v35 | v32 + sand rows d >= 2 mm from quality-first ('gq') SAM masks | 11.80 (better than v32 by 0.23 -> public sand row ~0.69 EMD better) |
| v36 | v35 + Lidl row from v13a | 11.80 (== v35 exactly: Lidl is private) |
| **v37** | **v36 + sand fines floors F(0.063)>=1, F(0.2)>=3 (KK 2-2/2-3/9-4 only)** | **11.80 (== v36 exactly: membership inference confirmed)** |
| **v38** | **v37 + Lidl row from calibrated point counts (`pipeline/lidl.py`)** | **11.80 (== v37 exactly: Lidl private, as expected)** |
| v40 | v38 with Lidl F(20) 77 -> 70 (hedge toward v13a/SAM 59; `python pipeline/lidl.py submissions/submission_v37.csv submissions/submission_v40.csv 0.333 70`). submitted 2026-10-18 | 11.80033 (== v38, as expected) |
| v39 | v38 + Muenster F(20) 32 -> 54 from 150 mm-window point counts (`pipeline/muenster.py`) | 14.46 (bad: Muenster truth F(20) is near/below 32) |

## Native-resolution segmentation (2026-10-14, `k_seg5_0`, outputs `out_seg5/`, analysis `pipeline/seg5.py`, `pipeline/stitch.py`)
- 512-px native regions of all 7 sand photos: Cellpose-SAM (cpsam) at 1x/2x/4x and SAM-H (64x64 points) at 4x (256 crop) and 8x (128 crop).
- Cellpose-SAM is useless here (2-36 % coverage, nothing on Airbus). SAM-H outlines are accurate but it detects nothing below ~25-30 px in its input: 4x finds almost no grains < 6 native px (0.31 mm), 8x finds some down to ~4 px.
- Coverage only 30-75 %; missed area contains blurred, low-contrast grains of all sizes.
- Stitched-density lognormal fit -> v34 public 18.66 (v32 12.03), i.e. the public sand is at least as fine as v32. The pure measured distribution is far too coarse: use measurements only relatively or after an efficiency correction.
- LoG blob detection and morphological granulometry (`pipeline/blob.py`, `pipeline/gran.py`) respond to texture/illumination; not usable.
- Image autocorrelation (`pipeline/acf.py`): every native sand photo has the same ~2.7 px correlation length (iPhone processing), and KK 2-3 downscaled 1.5x already falls below Airbus. Effective resolution is ~half the nominal 19.5 px/mm, so grains < ~0.25 mm cannot be measured from these photos; the sand fine tail stays a model (lognormal + k), calibrated only by the public sand.
- The seg6 calibration (downscale coarse KK sands to measure SAM detection efficiency, `k_seg6_*`, `pipeline/seg6_body.py`) was written but NOT run: the downscaled images are sharper per pixel than native fine-sand photos, so the efficiency would not transfer.

## Muenster point count (2026-10-17, v39 failed)
- 72 points with a 150 mm window shown at 2.67 px/mm (`pipeline/pointcount_big.py`, `pipeline/pc/mbig_*`): F(6.3) ~6, F(63) ~87 (both = v32), F(20) ~54 vs v32 32. v39 (only Muenster F(20) -> 54) went 11.80 -> 14.46.
- Likely cause: in the zoomed-out low-res window pebbles look smaller than they are. The earlier 50 mm window check at 8 px/mm (17 Muenster points) put almost every point on grains > 20 mm (F(20) ~10 %). The Lidl count used the 50 mm / 8 px/mm window (same as the train calibration), so v38 is not directly affected, but its F(20) 77 (vs v13a/SAM 59) is the least certain part of the Lidl row.
- Don't use large-window counts. Muenster F(20) lower than 32 is suggested by the 50 mm count, but it would be tuned on a public soil; leave it unless a stronger measurement supports it.

## Public-set membership (inferred from score deltas of past variants, not probing)
- Public sand is one of {Airbus BS6-3, Airbus BS12-5bis8, Kleinkummerfeld 18-3} (only rows whose EMD change >= |dPublic x 3| for every sand-only variant pair). v34 cost the full row change, so that sand's truth is at least as fine as v32 below 2 mm.
- Coarse public sample is very likely Muenster: wg 0 -> 0.5 -> 1.4 cut Lidl's < 2 mm fraction from 18 % to 0.2 % while public improved every time, which would need Lidl F(2) < ~2 %; all 4 Lidl photos show large fine-matrix zones (crushed recycled aggregate, likely 0/32). So Lidl is private and its v32 row (F(2)=0.2) was effectively tuned on Muenster.

## Visual checks (native crops, 1 mm scale bar)
- KK 2-2 / 2-3: coarse sand, grains 0.7-1.5 mm. Airbus BS6-3, KK 9-4: well sorted 0.3-0.5 mm. BS10, BS12, KK 18-3: blurrier with fine matrix; BS12 has moist clods/cracks. v32's ordering (F(0.63), F(0.063)) agrees with this.
- Sand gravel fractions (> 2 mm) from coarse-rung SAM look too high (BS6-3: SAM 5.2 %, eye ~1.5-2 %): the big-first greedy ('gb') takes sand clusters/clods/patches as grains. Quality-first ('gq') gives 1-1.5 points less.

## Results of v35-v37 (submitted 2026-10-17)
- All three public 11.80033. v35 < v32 (12.03): 'gq' gravel fractions help on the public sand.
- v36 == v35: Lidl row change (~24 EMD) did not move public, so **Lidl is private** (confirmed) and Muenster is the public coarse sample.
- v37 == v36: KK 2-2/2-3/9-4 are not public (confirms the membership inference). Public sand is still one of {BS6-3, BS12-5bis8, KK 18-3}.
- Final-pick candidates (2026-10-17): v38 and v37, both public 11.80; v39 is worse (14.46) and must not be picked. v38 = v37 + new Lidl row; v37 keeps the v13a Lidl row (v37's fines floors are a private-only bet; v36 is the hedge without them).

## Lidl row from manual point counts (2026-10-17, `pipeline/lidl.py`, `pipeline/pointcount*.py`, `pipeline/pc/`)
- SAM can't measure Lidl's matrix: the fines-area proxy (unsegmented + masks < 2 mm on rungs where 2 mm is resolved) rates washed Muenster (0.13) above dusty Lidl (0.10), because of voids/shadows and cobbles dropped by the 30 %-of-tile cap. Train calibration of that proxy: r 0.73, LOO RMSE ~10.
- Instead: 108 random points on the 4 Lidl photos, 50 mm native-res window, circles 2 / 6.3 / 20 mm; each point labelled by the grain under it: F < 2 mm, S 2-6.3, M 6.3-20, L > 20, V dark interstice. Lidl: F 9, S 14, M 34, L 20, V 31. No grain near 63 mm (largest ~45 mm long axis). Muenster check: 0 F out of 17 (washed gravel, as expected).
- Blind calibration of the same method on train gravels H368/H372/H181 (45 pts, shuffled; truth pooled F(2) 30, F(6.3) 60, F(20) 90): voids excluded 3 / 43 / 87, voids counted as < 2 mm 34 / 61 / 91. So surface counts miss fines hidden in interstices; the 20 mm split is reliable.
- Lidl fines are visible light dust and coarse zones look segregated, so voids get weight 1/3 as < 2 mm (0 -> F(2) 11.7, 1 -> 37). Fine tail = train-gravel median ratios F(d)/F(2). Row: F(0.002..0.63) 0.6 1.4 3.0 6.0 8.6 13.0, F(2) 22.1, F(6.3) 38.2, F(20) 77.1, F(63) 99.5. Bootstrap 80 %: F(2) 17.5-27, F(6.3) 32-44, F(20) 71-83. Consistent with a crushed 0/32 base course (German TL SoB envelope, midpoints ~22 / ~37 / ~70).
- `submissions/submission_v38.csv` = v37 + this Lidl row (`python pipeline/lidl.py submissions/submission_v37.csv submissions/submission_v38.csv 0.333`). Row change ~56 abs-sum vs v13a row (v13a: 18 / 24 / 59 / 95; SAM-only: 3 / 16 / 59 / 96, both put ~40 % above 20 mm and ~5 % above 63 mm, which the photos don't show). Submitted 2026-10-17: public 11.80033 == v37, as expected (Lidl private). Pure private bet.

## Queued submissions (history; all submitted 2026-10-17, see above)
- `submissions/submission_v35.csv` = v32 + sand rows for d >= 2 mm from 'gq' masks (`python pipeline/build5.py submissions/submission_v32.csv submissions/submission_v35.csv`). Changes each sand by 0.5-1.3 EMD.
- `submissions/submission_v36.csv` = v35 + Lidl row from v13a (F(2) 18, F(6.3) 24). Row change 24.4 EMD: if public moves, Lidl is public after all (and the sign says which row is right); if public equals v35 exactly, Lidl is private and v36 is the better private bet on visual evidence.
- `submissions/submission_v37.csv` = v36 + sand fines floors F(0.063) >= 1 %, F(0.2) >= 3 % (`python pipeline/floor.py submissions/submission_v36.csv submissions/submission_v37.csv 1.0 3.0`). Only KK 2-2/2-3/9-4 change (~0.5/1.9/0.3 EMD), none can be the public sand, so public must equal v36 (a check of the membership inference). Reason: train sands' real fine tails are heavier than lognormal (H616 F(0.063) 2.8 vs lognormal 1.8, 0.6 with k 1.2; H516 F(0.2) 7.6 vs 5.0 / 3.5); bins below 0.063 stay 0 (training labels are sieve-only for sands). Pure private bet, cannot be verified on public.
- Submitted 2026-10-17 in order v35, v36, v37 (the earlier scheduled jobs had died). Public 11.80033 for all three.

## What failed (don't repeat)
- Learned models (DINOv2 / handcrafted texture + ridge, multi-scale "fraction finer than K px" heads): site-grouped CV EMD ~44, cross-camera 60-85. They don't transfer to the iPhone test photos (train = Motorola/Samsung downscaled to 4.6 px/mm; test = iPhone 14/16 at 14-20 px/mm).
- DINO clod-vs-gravel classifier: nonsense on test. Colour-variety features are camera dominated.
- SAM under-detects grains below ~7 native px even with 192-px tiles; size densities over-represent 11-45 px objects ~1.7x on train gravels.

## Ideas not yet tried (biggest expected value first)
0. (2026-10-14) Native-resolution measurement of the sand tail is exhausted (see above). Remaining levers: the coarse private sample (Lidl, fines matrix), sand gravel fractions, fines floor at 0.063 mm.
1. Better sand measurement below 0.5 mm (6 private sands): e.g. SAM/Cellpose on native tiles upsampled more, or a classical blob/watershed granulometry at native resolution, cross-checked against the SAM points at >=0.71 mm.
2. The sand tail is a lognormal extrapolation; consider a fines floor (washed sands ~1-5 % < 0.063 mm) and a d<0.71 fit that uses the sam4 fine-tile points.
3. Muenster: cobbles larger than 30 % of a tile were dropped (mask area cap) -> F(63) may be biased; re-run SAM on the coarsest rungs without the cap.
4. Avoid heavy public-LB tuning: only 3 public soils; each public sample is worth ~1/3 of the score.

## Final-pick decision (2026-10-18)
- Lidl F(20): did NOT recount with a 75-100 mm window (that is the v39 failure mode: low-res windows undersize pebbles). The validated 50 mm count gives 77 (bootstrap 71-83); v13a/SAM say 59; TL SoB 0/32 envelope midpoint ~70. v40 uses 70 (row change vs v38 = 7 abs-sum, tiny vs the 56 row change v38 already took).
- Picks: **v40 + v37**. v40 = best-estimate Lidl; v37 = independent hedge with v13a Lidl row (same sands/fines floors). v38 is dominated by v40 unless F(20)=77 is trusted fully. Alternative if preferring count-faith: v38 + v37.
- Idea 2 (sand >=2 mm gq-SAM vs 50 mm point counts on private sands) not done; Kaggle submissions today: 0 used.
- v41 (built 2026-10-18, NOT submitted; public must equal 11.80033): v40 with >=2 mm columns of the 4 surely-private sands (BS10-4bis7, KK 2-2/2-3/9-4) blended 50/50 with v32's. Unverifiable hedge, tiny effect; v40 + v37 remain the picks.
- 2026-10-18 submitted v41, v42 (Lidl F20 65), v43 (void weight 0.5, F20 70), v44 (Lidl F20 74): all public 11.80033 (private-only variants, no information). 5/5 slots used today. Final picks still to be ticked manually on Kaggle: v40 + v37.

- 2026-10-24 check: no new submissions since 2026-10-18 (0 used today). Final picks unchanged: v40 + v37, tick manually on Kaggle (Submissions page, "Your Best Work"/select checkboxes). Do NOT pick v39.

- 2026-10-24 decision: sand >=2 mm vs 50 mm point-count check judged NOT worth doing (effect ~0.1-0.2 on final score, unverifiable on public, point-count noise ~ same size as the correction). No submissions made. Final picks unchanged: v40 + v37 (tick manually on Kaggle); never v39.

- 2026-11-18 resolution-extrapolation test (Kaggle CPU kernel k_res_0, adapted from sadamtorres watershed stereology; results pipeline/res/out/stereo_res.csv): measured F(0.63) on the 7 sands at 6/9/13/19.5 px/mm = ~22 / 48 / 51 / 46 (non-monotone, peaks at 13 px/mm), so no clean h->0 trend to extrapolate; F(2) ~95-100 for all. Ordering agrees with v37 (2-3 < 2-2 < 9-4 < BS6-3/BS10 < BS12/18-3) but level is ~20 below v37 (coarse-biased, same as v34). Verdict: no principled adjustment, nothing submitted. Picks unchanged: v40 + v37. Compute rule: run everything on Kaggle, never locally.

- 2026-11-22 research: (1) Host (discussion 747242): GRAI3 model use "permitted" but submissions from digitized published test curves or from running test photos through GRAI3 are NOT prize-eligible (only excluded from prizes, stay on private LB). Decision: we do NOT use GRAI3/digitized curves (test-label lookup; against our no-leak rule). (2) The Soranzo Data-in-Brief dataset (PMC12152572) IS the competition training set (same F827/H0xx ids, Motorola Edge + Samsung A52); no extra data. Deep/Visual Granulometry (Hannover) = concrete aggregate, CC BY-NC, wrong domain. (3) Open question on final scoring of the 2 picks unanswered by host (discussion 759942); assume standard Kaggle (best of the two on private). Deadline 2026-11-30. Picks unchanged: v40 + v37.

## 2026-12-02 wrap-up: private scores revealed, repo published
- Private scores (public in brackets): v13a 68.98 (35.11), v20 17.53 (16.65), v24 15.26 (15.06), v32 21.68 (12.03), v35 21.11 (11.80), v37 17.52, **v38 15.08**, v39 15.08, v40 15.59, v41 15.72, v42 15.94, v43 15.47, v44 15.30. Best private = v38/v39 (Lidl F(20)=77 from point counts beat the hedged 70).
- GitHub: https://github.com/hammadfarooq-ai/soil-grain-size-from-photos (public). Layout: pipeline/, kaggle_kernels/, submissions/, early_experiments/, docs/, assets/. Competition data, derived photo crops, pickles and `pub/` (someone else's notebook) are git-ignored.
- All 14 `soil-grain-*` Kaggle kernels set to public (Apache 2.0). No kernel needed deleting (no secrets, no leaked/probed data). Other competitions' kernels on the account were not touched.
