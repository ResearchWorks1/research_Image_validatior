# AAWF AI-image indicator: supervisor demonstration guide and evidence inventory (2026-12-08)

Everything here runs on the laptop, with no Google Colab. Every number below comes from an existing report or from a run made on 2026-12-08. No protected evaluation image was opened, nothing was retrained or regenerated, and no frozen file was changed.

---------------------------------------------------------------------------------------------------------------------------------
## 1. Demonstration (PowerShell)

### 1.1 V1: the trained, frozen indicator (real model predictions)
```powershell
cd .\indicator_v1
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe eval\freeze.py --check          # expect: freeze check: PASS
.\.venv\Scripts\python.exe app.py                          # then open http://127.0.0.1:8765  (models load ~10 s)
```
- **Upload:** the first image of each kind takes about 35 s on this laptop's CPU (local and conventional patch branches).
- **Images to upload** (V1 development split, known creation history, not the held-out test), from
  `.\indicator_v1\data_dev\colab250\devgen\images\dev\oi_079d97fafdc95e27\`:

  | File | What it is |
  |---|---|
  | `A.png` | authentic Open Images photo |
  | `N.png` | conventional non-AI edit (Telea inpainting) |
  | `P_kandinsky_sp.png` | partial AI edit (Kandinsky inpainting spliced in) |
  | `P_sdxl_sp.png` | partial AI edit (SDXL inpainting spliced in) |
  | `P_sd2_fr.png` | partial AI edit (SD2 regeneration) |
  | `F.png` | fully AI-generated (SDXL) |
  | `V_vae_mse.png` | VAE-reconstruction control (no semantic edit) |

  The same kinds are in `...\dev\oi_062973d55a1303d6\` and `...\dev\oi_08053556dc12be2d\`.
- **External examples:**
  - `.\indicator_v1\samples\susy\dalle-3-images__photo_104@28-01-2023_15-22-27.jpg` (DALL·E 3) and `coco__000000001353.jpg` (photo);
  - EXT-001: `.\external_cases\EXT-001_scooter_rental_kandy\v1_app_output\Scooter_rental_kandy.png`. It is a documented failure case, shown qualitatively only. It contains personal data, so keep it on the laptop.
- **Ready-made results** (already produced, so no waiting in the meeting):
  `.\indicator_v1\outputs\supervisor_demo_20261208\`.
  - `SUMMARY.md` / `summary.csv`: every result, including misses and uncertain ones.
  - One folder per source, holding for each image `*_aawf.json` (full prediction), `*_local_heatmap.png`, `*_conventional_heatmap.png` and `*_forensic_heatmap.png`.
  - `app_test\`: browser-app responses for A, P_kandinsky_sp and F. They are identical to the command-line results.
  - `selection.json`: how the examples were chosen (the first three dev sources by id; seven fixed kinds each; never chosen by result).

### 1.2 V2: development mode (interface and pipeline only; **not** model predictions)
```powershell
cd .\indicator_v2
..\.venv\Scripts\python.exe app\server.py --dev            # http://127.0.0.1:8770  (red banner: synthetic weights)
..\.venv\Scripts\python.exe app\demo.py --dev --ext001     # writes app\demo_out\<time>\index.html
..\.venv\Scripts\python.exe tests_app.py                   # 9/9 PASS on 2026-12-08
```
- The 2026-12-08 demo page is `.\indicator_v2\app\demo_out\20261208_172841\index.html`.
- **Every V2 output in this mode has `model_status.is_model_prediction = false`.** The scores come from synthetic weights and mean nothing. Show the interface, never the numbers.

---------------------------------------------------------------------------------------------------------------------------------
## 2. What the 2026-12-08 V1 demo showed (24 images; nothing removed)

| Outcome (decision layer) | Count |
|---|---|
| Partial-AI evidence detected (P, Kandinsky splice) | 1 of 9 P |
| Full-AI: global models above threshold in 3/3 seeds (2 F) or 1/3 (1 P), but the global rule is disabled, so "not determined" | 3 |
| AI not detected (7 P, 1 F with 0/3 seeds) | 8 of 12 AI |
| Conventional manipulation detected (N) | 1 of 3 N |
| N missed | 2 |
| Authentic (A): no evidence (consistent, not proof of authenticity) | 3 of 3, no false alarm |
| VAE controls: no AI evidence | 3 of 3 |
| External: DALL·E 3 detected (global 3/3, local above threshold); COCO photo no evidence; EXT-001 missed as AI (manipulation evidence only), as documented | 3 |

- **Every category is "uncertain".** No A/N/P/F category rule met its development support criteria, so V1 deliberately never names a category.
- **Runtime:** about 35 s per image (median 35.4 s) on this laptop, against 1.1–2.3 s in the V1 README for the global branch only. The local and conventional patch branches dominate.
- **This is a qualitative demonstration on development data, not an accuracy estimate.** V1 accuracy is reported only by the single held-out evaluation (§4.1).

---------------------------------------------------------------------------------------------------------------------------------
## 3. V2 status: implemented vs still needs trained weights

| Component | Status |
|---|---|
| Protocol frozen (A1, A2, A2.1 amendments approved); `eval/protocol_freeze.py` check | **done**, PASS on 2026-12-08 |
| Data pipeline, shortcut gate, train/test disjointness, sealing, deterministic OpenFake selection | **implemented**; run on Colab (TrainDev complete; A2 shortcut audit passed: photo AUC 0.457) |
| Feature extraction (global CLIP/DINOv2 heads, hires local grid, forensic comparator, context statistics) | implemented and CPU-tested; **Colab run pending** (V2_Features) |
| Local AI-edit and conventional detectors, out-of-fold scoring, AAWF/comparator fusion, calibration, S8 rules, model freeze | implemented and tested on synthetic data; **needs V2_Train** |
| Sealed evaluation (S1–S10, H1/H2, H8→H5→H3, V1 comparison) | implemented and tested end to end on synthetic data; **needs V2_Evaluate after training** |
| Local app (photo/graphic, heatmaps, AAWF context, JSON export, V1 side-by-side) | **working** in `--dev` and `--mock` modes; **trained mode needs `app\models\v2_bundle` + `freeze_v2.json`** (does not exist yet) |

---------------------------------------------------------------------------------------------------------------------------------
## 4. Positive findings that the completed experiments support (with their limits)

### 4.1 V1 held-out evaluation (single frozen run, 2026-12-05; 374 images from 34 photos; descriptive only)
Source: `indicator_v1\eval\v1_heldout\heldout_report.json`. With 34 photos, the pre-declared false-positive criterion cannot be met even with zero false positives, so no pass/fail claim is made.

| Finding | AUC [95% photo-bootstrap CI] |
|---|---|
| Global: fully AI vs authentic | **0.964** [0.911, 0.999] |
| Global: fully AI vs non-AI edited | 0.921 [0.844, 0.978] |
| Conventional branch: non-AI edited vs authentic | **0.938** [0.882, 0.984] |
| Local: unseen-editor (Kandinsky) splices vs authentic | **0.950** [0.908, 0.983] |
| Local: seen-editor splices vs authentic | 0.763 [0.693, 0.836] |
| Localisation on seen splices | mean IoU 0.42, F1 0.56 |

**Limits:**
- At the frozen thresholds sensitivity is low: the local rule flags only 14 of 68 seen splices.
- The global rule is disabled because of its false alarms on non-AI edits.
- The global branch hardly separates partial edits from authentic photos (AUC 0.57).
- All 374 held-out decisions are "uncertain".

### 4.2 Earlier pre-registered pilots (all independently recomputed; verdicts unchanged)
**F1 adaptive fusion** (`reports\AAWF_F1_VALIDATION.md`). Verdict: NOT SUPPORTED.
- **Positive:** fusion beats the best single detector, AUC 0.950 vs 0.934. This is Holm-significant, but smaller than the pre-registered margin.
- **Negative:** adaptive fusion shows no evidence of a difference from fixed fusion.

**F2 robust fusion** (`reports\AAWF_F2_VALIDATION.md`). Verdict: NOT FEASIBLE.
- **Positive:** robust thresholding roughly halves the worst-condition false-positive rate (0.216 → 0.123) and keeps clean AUC at 0.945–0.948.
- **Negative:** blur and noise trade-offs prevent meeting P1 in all seeds.

**F3** (`reports\AAWF_F3_T2_RESULT.md`): T2 reproduction **PASS** at decision level (not bit-exact). The F3 experiment itself has not been run.

**R3-D8 … R3-D10b** (`reports\PHASE2_R3D*_VALIDATION.md`): all NOT SUPPORTED. They are well-documented negative results: smoothing and downscaling drive authentic false positives.

**CIFAKE v1** (`reports\VERIFICATION_cifake_v1.md`): the laptop reproduction matches Colab (test AUC 0.9976 vs 0.9956). It degrades under blur and downscaling, which is a known limitation; CIFAKE is 32 px.

**V2:** the A2 shortcut audit passed after the format and size shortcut was removed (photo AUC 0.457, graphic 0.46). This shows that the V2 training data no longer separates classes by processing metadata. There are **no V2 accuracy results yet**, and no AAWF superiority is claimed (`indicator_v2\AMENDMENT_A2_1.md` §3 lists the stated limitations).

---------------------------------------------------------------------------------------------------------------------------------
## 5. Evidence inventory (exact paths)

### Trained models
| Model | Path | Status |
|---|---|---|
| V1 global (F2 level-1, 3 seeds) | `data\incoming\aawf_fusion_p2\models\final_s{0,1,2}.pkl` | hash-checked by the V1 freeze |
| V1 global heads (R3-D9) | `data\incoming\r3d9_aligned\models\{TF,TV}__{clip,dino}__s{0,1,2}.npz` | hash-checked |
| V1 local AI-edit model | `indicator_v1\models\local_cmp_250src\C1_forensic_crop__lr__T_local.joblib` (sha 86145d96…) | frozen |
| V1 conventional model | `indicator_v1\models\nonai_cmp_250src\NA_dino_grid__lr.joblib` | frozen |
| V1 freeze record | `indicator_v1\config\freeze_v1.json` (sha b3d7f1af…); check PASS 2026-12-08 | — |
| V1 decision rules | `indicator_v1\config\decision_v1.json` | — |
| V1 frozen backup | `Backup\aawf_indicator_v1_frozen_20261205\` (tar + SHA256SUMS) | — |
| CIFAKE v1 | `models\cifake_v1\` | verified 2026-11-19 |
| V2 | none yet (`indicator_v2\app\models\` does not exist); `app\dev_bundle\` is synthetic | — |

### Datasets
| Dataset | Path / location | Status |
|---|---|---|
| V1 250-source dev data | `indicator_v1\data_dev\colab250\devgen\` (2,750 rows; train 1,958 / dev 418 / held-out 374; all files present) | — |
| V2 training/dev data | Drive `AAWF_indicator_v2/traindev_v1/` | 3,750 audited rows; Drive only |
| V2 sealed test | Drive `AAWF_indicator_v2/sealed_v2/` | 1,620 / 1,680; not sealed yet; Drive only |
| Phase-2 / F-series data and outputs | `data\incoming\*`, `data\colab_runs\*` | some protected sets inside; see the restricted-path rule |

### Reports and records
| Item | Path |
|---|---|
| V1 | `indicator_v1\README.md`; `indicator_v1\eval\v1_heldout\`; `indicator_v1\eval\dev_250\`; `indicator_v1\verify\` |
| V2 protocol and amendments | `indicator_v2\PROTOCOL_V2.md`, `AMENDMENT_A2.md`, `AMENDMENT_A2_1.md`, `config\protocol_freeze.json`, `config\amendment_A2*.json` |
| V2 run guide | `indicator_v2\colab\dist\RUN_V2.md` |
| F1, F2, F3, R3, Phase 2 | `reports\` (89 files), `docs\` (designs and guides), `data\colab_runs\*_review\` (review records) |
| External case | `external_cases\EXT-001_scooter_rental_kandy\case_record.json` |

### Source code
| Component | Path |
|---|---|
| V1 | `indicator_v1\` (`indicator.py`, `app.py`, `local_branch.py`, `conventional_branch.py`, `decision.py`, `eval\`) |
| V2 | `indicator_v2\` (`processing\`, `features\`, `global_head\`, `local_det\`, `fusion\`, `eval\`, `colab\`, `app\`; tests `tests_v2.py` / `tests_a2.py` / `tests_app.py`) |
| F-series and R3 | `experiments\aawf_f1`, `aawf_f2`, `aawf_f3`, `review_p2` |
| Early modules | `ai_detection_module\` |

---------------------------------------------------------------------------------------------------------------------------------
## 6. Colab progress: recorded locally vs needs checking on Drive

| Stage | Status | Evidence |
|---|---|---|
| V2 smoke test, PixArt fix | completed, reviewed | recorded in the protocol and project notes |
| V2_TrainDev + A2 shortcut audit | **completed, PASS** | numbers recorded in `indicator_v2\AMENDMENT_A2_1.md`; the json files themselves are on Drive only |
| V2_SealedTest cells 1–6b (incl. 5b usage.json check, 6b disjointness) | completed according to your report | `traindev_v1/usage_verification.json`, `sealed_v2/train_test_disjoint.json` are **on Drive only: check them** |
| V2_SealedTest cell 7 (seal) | **failed**: G_unseen_z-image-turbo 0/60 | recovery prepared: `indicator_v2\colab\recover_cell.py` (R1 diagnosis → R2 fill → 6b → 7) |
| V2_Features, V2_Train, V2_Evaluate | not started | — |
| Laptop: V1 baseline on sealed test, runtime, final report | not started (needs the seal and Evaluate) | — |
