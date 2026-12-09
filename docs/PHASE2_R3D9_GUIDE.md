# R3-D9 aligned-pair pilot: how to run it on Colab (CPU)

> **Public clone note:** This is a historical runbook for the original research
> environment, not a standalone fresh-clone procedure. The referenced package,
> Drive inputs, and generated manifests are not included. See
> [`RUNNING_RESEARCH.md`](RUNNING_RESEARCH.md) for what can be run from this
> repository.

* Exploratory pilot: read-only for all existing data. No image generation, and no change to the F2 gate (0.65), the splits or the evidence.
* CP2 and Phase 3 are not approved.
* Design: `docs/PHASE2_R3D9_ALIGNED_PAIR_DESIGN.md` (v2).

## What you need
| Item | Value |
|---|---|
| Notebook | `.\experiments\r3d9\colab\Phase2_R3D9_CPU_AlignedPairs.ipynb` |
| Package | `.\experiments\r3d9\dist\aawf_r3d9_package.zip` (version `phase2_r3d9_cpu_v1`; sha256 `28c2a21980e87639b001b84634d339d898bc0bfcf94d2d9d4f6b793da5cd6c02`) |
| Runtime | **CPU** (standard, free). No GPU, no HF token: CLIP and DINOv2 are public |
| Settings | none. `LAPTOP_DRYRUN = False` is enforced on Colab |
| Time | about 1.5–3 h, resumable (laptop measurements in the delivery note) |
| Drive | about 50–150 MB of new files (features, models, reports), only in `phase2_store/r3d9_aligned/` |
| VM disk | about 2 GB |

## Steps
1. Upload `aawf_r3d9_package.zip` to **My Drive → AAWF**. Keep the v10 and R3-D8 packages; don't touch `phase2_store`.
2. Colab: **File → Upload notebook** → `Phase2_R3D9_CPU_AlignedPairs.ipynb` → **Runtime → Change runtime type → CPU** → **Run all**. Approve Drive.
3. If the runtime disconnects: reconnect and **Run all** again.
   * Cached features, the freeze and finished stages are restored from Drive.
   * The freeze is never recomputed differently.
4. When the last cell prints `R3-D9 PILOT COMPLETE`:
   * download **phase2_store → r3d9_aligned**;
   * put it in `.\data\incoming\r3d9_aligned\` and tell me.

## What each cell shows
| Cell | Expected |
|---|---|
| 0 | `dependencies OK` with versions |
| S | `tests_phase2 30/30`, `tests_run3 43/43`, `aawf_r3d8.tests_r3d8 16/16`, `aawf_r3d9.tests_r3d9 15/15`; package and config sha256; `writes only to …/r3d9_aligned` |
| I | `inputs verified: {'run3_validation': 19, 'run2_clean': 1}`; `photos S/C/X: 119 28 55`; `VAE equivalence: DIFFERENT (SDXL vs PixArt)` |
| P | config sha256 `26953091…f1d1` |
| 0R | `H3 0.8345 … VAE controls {0.5736, 0.5777, 0.477} … ok True`. If not ok, it stops: send me the output |
| F | `S features ready` |
| SEL | `FROZEN. primary TV backbone: …`, the freeze sha256, C1 / C5 / C6 by seed |
| C | `VERDICT: SUPPORTED / PARTIAL / NOT SUPPORTED`, the failed criteria, E-AF per contrast with exact TP/FN/FP/TN, Holm |
| X | FLUX numbers (exploratory) |
| E | TGIF SD2 photo counts. A failure here is recorded and does **not** affect the primary results |
| R | the report, then `R3-D9 PILOT COMPLETE` |

"NOT SUPPORTED" and "PARTIAL" are valid scientific outcomes, not malfunctions.

## Outputs (`phase2_store/r3d9_aligned/`)
| Kind | Files |
|---|---|
| Configuration and checks | `config.json`, `config.sha256`, `stage0.json` |
| Features | `features/<set>__<view>__s<seed>.npz` (S, C, X, E) |
| Models | `models/<contrast>__<backbone>__s<seed>.npz` (frozen) and `…__oof.npz` |
| Selection | `S_results.json` (C1, nested CV, thresholds, LODO, JPEG history, score correlations) |
| Lock | `freeze.json`, `freeze.sha256` |
| Validation | `C_results.json`, `verdict.json` |
| Exploratory | `X_results.json` (FLUX), `E_results.json` or `E_failed.json` (TGIF) |
| Report | `r3d9_report.json`, `R3D9_REPORT.md` |

## Recovery
| Problem | What to do |
|---|---|
| Disconnect, timeout or new session | Run all again (resumes) |
| `checksum differs from the verified laptop record` | Stop and send the output |
| Stage 0 not ok | Stop and send the output |
| `DIFFERENT config.json` / `… DIFFERENT content` / `frozen model changed` / `S_results.json changed after the freeze` / `selection_frozen.json changed after locking` | Refused: the freeze or its inputs were altered. The last message comes from the shared R3-D8 lock helper and refers to **freeze.json** here. Do not delete anything; send the output |
| TGIF download fails | Already isolated: the run continues and records `E_failed.json` |
| Out of memory | Restart the session, then Run all |
