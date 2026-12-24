# AAWF-F2 robustness-constrained fusion (primary): how to run it on Colab (CPU)

> **Public clone note:** This is a historical runbook for the original research
> environment, not a standalone fresh-clone procedure. The referenced package,
> Drive inputs, and generated manifests are not included. See
> [`RUNNING_RESEARCH.md`](RUNNING_RESEARCH.md) for what can be run from this
> repository.

* Exploratory, on development data.
* No new images and no new feature extraction: the AAWF-F1 feature store is used **read-only**.
* Unchanged: CP2 and Phase 3 NOT APPROVED; the F2 gate stays 0.65.
* Design: `docs/AAWF_F2_ROBUST_FUSION_DESIGN.md` (§12 = frozen specification).
* **Status (2026-11-27): APPROVED for the full Colab CPU run.**
  - Package sha256 `027a427e3e012ec5d8414704ec6af079af3be10c8b6f24cbce938af34f448703`, unchanged since the laptop verification (`results/reports/AAWF_F2_R3D10B_DELIVERY_REPORT.md`).
  - Start it yourself; it is never started automatically.

## What you need
| Item | Value |
|---|---|
| Notebook | `.\experiments\aawf_f2\colab\AAWF_F2_CPU_RobustFusion.ipynb` |
| Package | `.\experiments\aawf_f2\dist\aawf_f2_package.zip` (version `aawf_f2_cpu_v1`; sha256 in `dist\aawf_f2_package.zip.sha256` and in the delivery note) |
| Frozen config | sha256 `ec9278820b232789eabd8ae2113f1691d491a2605dba9db38c159229cb26e164` |
| Needs on Drive (read-only) | `phase2_store/run3_validation`, `run2_clean`, `r3d9_aligned`, **`aawf_fusion_p1`** (the AAWF-F1 results, including `features/` and `S/`) |
| Runtime | **CPU** (standard, free). No GPU, no HF token, no model downloads. The only internet download is the TGIF images for the exploratory E cell (see below) |
| Time | about **1.5–3 h**, resumable per seed and stage, plus **about 5–25 min for the TGIF download** in cell E |
| Drive | under 100 MB new output, only in `phase2_store/aawf_fusion_p2/` |
| VM disk | about 2.5 GB (inputs about 0.6 GB including the F1 features, plus about 0.45 GB of kept TGIF images); RAM < 4 GB (laptop dry run peak: 0.77 GB) |

## Steps
1. Upload `aawf_f2_package.zip` to **My Drive → AAWF**. Keep every other package and every `phase2_store` folder unchanged.
2. Colab:
   1. **File → Upload notebook** → `AAWF_F2_CPU_RobustFusion.ipynb`.
   2. **Runtime → Change runtime type → CPU**.
   3. **Run all**, and approve Drive.
3. If the runtime disconnects: **Run all** again.
   * Finished seeds, the E4 measurements and the freeze are restored from Drive.
   * A verified freeze is never recomputed.
4. When the last cell prints `AAWF-F2 PILOT COMPLETE`:
   * download **phase2_store → aawf_fusion_p2**;
   * put it in `.\data\incoming\aawf_fusion_p2\` and tell me.

## What each cell shows
| Cell | Expected |
|---|---|
| 0 | `dependencies OK` |
| S | `30/30`, `43/43`, `16/16`, `15/15`, `aawf_f1.tests_f1 15/15`, `aawf_f2.tests_f2 13/13`; package and config sha256; `writes only to …/aawf_fusion_p2` |
| I | `inputs verified: {'run3_validation': 19, 'run2_clean': 1, 'r3d9_aligned': 33, 'aawf_fusion_p1': 226}`; `R3-D9 freeze verified`; `photos S/C/X: 119 28 55`; the 10 + 8 conditions |
| P | config sha256 `ec927882…e164` |
| M | `[E4] S <condition>: 119 photos` × 18, then `E4 operator measurements (S) ready` |
| N | `[F2] fold k: estimator E? (adaptive ok / NOT EVALUABLE) | RF w … | RA cells … | AN kappa …` (5 per seed); per seed `stage 0 {… max_abs_diff … 0.0 … ok True}` and the arm summary; `FROZEN. freeze sha256 …`; `VERDICT …`; failed criteria; Holm; per-seed estimator leakage and accuracy |
| C | per-seed TPR and wFPR for RF, RA, R2 (**exploratory second look**) |
| X | FLUX (exploratory) |
| E | after the download (see below): `[E4] E clean: 80 photos`, then `TGIF photos: {'sd2-fr': 40, 'sd2-sp': 40} | RA / RF AUC by variant …` (exploratory illustration). A mismatch with the F1 TGIF photo set, or a download failure, is recorded in `E_failed.json` and does not affect the primary results |
| R | the report, then `AAWF-F2 PILOT COMPLETE` |

**All of these are valid scientific outcomes:**
* ADAPTIVE NOT EVALUABLE WITHOUT LEAKAGE;
* THRESHOLD-ONLY SUFFICIENT;
* ROBUST FIXED SUFFICIENT;
* PARTIAL;
* NOT FEASIBLE.

## TGIF download in cell E: expect a long silent period
Cell E streams three TGIF archives from the official imec share, keeping only the 80 selected photos. Measured on the laptop on 2026-11-27:

| Archive | Streamed | Kept | Time (laptop) |
|---|---|---|---|
| `sd2-sp_training.tar.gz` (stops after `bottle`, `toaster`) | about 0.31 GB | 240 files | 2–3 min |
| `sd2-fr_training.tar.gz` (stops after `cat`) | about 0.12 GB | 240 files | under 1 min |
| `orig_training.tar.gz` (stops after `bottle`, category 45 of the tar) | **about 4.8 GB** | 243 files | **about 19 min** |

In total about **5.3 GB is streamed and about 0.45 GB kept** on the VM disk. No Drive space is used, because the images are never synced.

**Expected silent period:**
- Cell E prints nothing during the download.
- During the orig archive, no file is written for **about 10–20 minutes** while the stream passes categories that are not needed.
- This is normal. **Do not interrupt it.**
- Colab's network is usually faster than the laptop's.

If the share is slow or unreachable, or the runtime disconnects:
- Run all again; the download restarts from the beginning.
- If the download fails, the error is recorded in `E_failed.json`. This is acceptable: E is an exploratory illustration and the primary results (S, freeze, C) are unaffected.

## Recovery
| Problem | What to do |
|---|---|
| Disconnect, timeout or new session | Run all again (resumes) |
| `checksum differs from the verified record` (any input, including `aawf_fusion_p1/...`) | Stop and send the output. Do not modify the F1 folder |
| `STOP: AAWF-F1 not reproduced exactly` (stage 0) | Stop and send the output. This means the Colab library versions changed in a way that alters F1's numbers; nothing is frozen yet |
| `DIFFERENT config.json` / `… changed after the freeze` / `frozen S file changed` / `frozen final model changed` / `selection_frozen.json changed after locking` | Refused: the freeze or its inputs were altered. The last message comes from the shared lock helper and refers to **freeze.json**. Do not delete anything; send the output |
| Out of memory | Restart the session, then Run all |
| Cell E silent for 10–20 min | Normal (TGIF orig stream, see above); wait |

**What to download after completion:**
- Download only `My Drive/AAWF/phase2_store/aawf_fusion_p2/`.
- It contains config, freeze, S, models, features_op, S/C/X/E results, `f2_report.json` and `AAWF_F2_REPORT.md`, under 100 MB in total.
- Put it in `.\data\incomingawf_fusion_p2\`.
- Do not download or modify any other `phase2_store` folder.
