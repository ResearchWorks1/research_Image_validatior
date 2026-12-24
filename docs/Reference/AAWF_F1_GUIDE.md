# AAWF-F1 adaptive fusion pilot (primary): how to run it on Colab (CPU)

> **Public clone note:** This is a historical runbook for the original research
> environment, not a standalone fresh-clone procedure. The referenced package,
> Drive inputs, and generated manifests are not included. See
> [`RUNNING_RESEARCH.md`](RUNNING_RESEARCH.md) for what can be run from this
> repository.

* Exploratory pilot. Global AI-generation detection only, with **no partial-edit claim**.
* Unchanged: CP2 and Phase 3 NOT APPROVED; the F2 gate stays 0.65.
* Design: `docs/AAWF_FUSION_PILOT_DESIGN.md` (v2 + §11 final corrections).

## What you need
| Item | Value |
|---|---|
| Notebook | `.\experiments\aawf_f1\colab\AAWF_F1_CPU_AdaptiveFusion.ipynb` |
| Package | `.\experiments\aawf_f1\dist\aawf_f1_package.zip` (version `aawf_f1_cpu_v1`; sha256 in `dist\aawf_f1_package.zip.sha256`) |
| Frozen config | sha256 `7fde8d3526369a84ab2ce756fb449c2d21dc1690d8a3e9eb649677673e72462e` |
| Needs on Drive (read-only) | `phase2_store/run3_validation`, `phase2_store/run2_clean`, **`phase2_store/r3d9_aligned`** (the R3-D9 results; the frozen detectors are taken from there) |
| Runtime | **CPU** (standard, free). No GPU, no HF token |
| Time | about **3–5 h**, resumable per condition and stage |
| Drive | about 100–200 MB, only in `phase2_store/aawf_fusion_p1/` |
| VM disk | about 2 GB; RAM < 4 GB |

## Steps
1. Upload `aawf_f1_package.zip` to **My Drive → AAWF**.
   * Keep every other package.
   * Check that `phase2_store/r3d9_aligned` is still on Drive, unchanged (the notebook verifies it against its checksums).
2. Colab:
   1. **File → Upload notebook** → `AAWF_F1_CPU_AdaptiveFusion.ipynb`.
   2. **Runtime → Change runtime type → CPU**.
   3. **Run all**, and approve Drive.
3. If the runtime disconnects: reconnect and choose **Run all** again.
   * Finished conditions, the nested results and the freeze are restored from Drive.
   * A verified freeze is never recomputed.
4. When the last cell prints `AAWF-F1 PILOT COMPLETE`:
   * download **phase2_store → aawf_fusion_p1**;
   * put it in `.\data\incoming\aawf_fusion_p1\` and tell me.

## What each cell shows
| Cell | Expected |
|---|---|
| 0 | `dependencies OK` with versions |
| S | `tests_phase2 30/30`, `tests_run3 43/43`, `tests_r3d8 16/16`, `tests_r3d9 15/15`, `aawf_f1.tests_f1 15/15`; package and config sha256; `writes only to …/aawf_fusion_p1` |
| I | `inputs verified: {'run3_validation': 19, 'run2_clean': 1, 'r3d9_aligned': 33}`; `R3-D9 freeze verified: 042d144c066e8c47 \| frozen models 30`; `photos S/C/X: 119 28 55`; the 10 K_train and 8 K_unk conditions |
| P | config sha256 `7fde8d35…462e` |
| F | one line per condition (18), e.g. `[features] S blur0.8: 119 photos x 4 types x 3 seeds (… s)`, then `S features ready` |
| N | `[nested] fold k: lambda … best single … recipes …` (5 per seed), then per seed `AUC M5 … M6 … BEST … \| wFPR …`; `FROZEN. freeze sha256 …`; `VERDICT (training photos, nested out-of-fold): …`, the failed criteria, primary improvements and Holm |
| C | per-seed AUC and wFPR, and `direction vs S` (**exploratory second look**; never confirmation) |
| X | FLUX numbers (exploratory) |
| E | TGIF photo counts and M6 AUC per variant (exploratory illustration). A failure here is recorded (`E_failed.json`) and does **not** affect the primary results |
| R | the report, then `AAWF-F1 PILOT COMPLETE` |

ADAPTIVE FUSION SUPPORTED, FUSION SUPPORTED (ADAPTIVITY NOT SHOWN), PARTIAL and NOT SUPPORTED are all valid scientific outcomes.

## Outputs (`phase2_store/aawf_fusion_p1/`)
| Kind | Files |
|---|---|
| Configuration and checks | `config.json`, `config.sha256`, `r3d9_check.json` |
| Features | `features/<S\|C\|X\|E>/<condition>__s<seed>.npz`, `…__meas.npz` |
| Nested results | `S/pred_s<seed>.npz`, `S/zout_s<seed>.npz`, `S/folds_s<seed>.json` |
| Final models | `models/level1_final_s<seed>.pkl` |
| Results and verdict | `S_results.json` (all metrics, criteria, estimator and shortcut diagnostics), `verdict.json` |
| Lock | `freeze.json`, `freeze.sha256` |
| Exploratory | `C_results.json` (second look), `X_results.json`, `E_results.json` or `E_failed.json` |
| Report | `f1_report.json`, `AAWF_F1_REPORT.md` |

## Recovery
| Problem | What to do |
|---|---|
| Disconnect, timeout or new session | Run all again (resumes) |
| `checksum differs from the verified laptop record` (including any `r3d9_aligned/...` file) | Stop and send the output. Do not edit R3-D9 files |
| `R3-D9 freeze.json is not the reviewed freeze` / `frozen model changed` | Stop and send the output |
| `DIFFERENT config.json` / `… changed after the freeze` / `frozen S file changed` / `frozen level-1 model changed` / `selection_frozen.json changed after locking` | Refused: the freeze or its inputs were altered. The last message comes from the shared lock helper and refers to **freeze.json**. Do not delete anything; send the output |
| TGIF download fails | Already isolated; the run continues |
| Out of memory | Restart the session, then Run all |
