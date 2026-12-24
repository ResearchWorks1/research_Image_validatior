# R3-D8 CPU investigation: how to run it on Colab

**Read-only for all existing data.**
* No image generation and no training.
* The 0.65 gate, the splits, labels, prompts, seeds and run-3 evidence are unchanged.
* Design: `docs/PHASE2_R3D8_MITIGATION_DESIGN.md` (v2).

## What you need
| Item | Value |
|---|---|
| Notebook | `.\experiments\r3d8\colab\Phase2_R3D8_CPU_Mitigation.ipynb` |
| Package | `.\experiments\r3d8\dist\aawf_r3d8_package.zip` (version `phase2_r3d8_cpu_v1`, sha256 `e97d2459112edefabfc25ed0bb10d1bba93e7b7891a0059e98fdc480b06fe53e`) |
| Runtime | **CPU** (standard, free). No GPU and no HF token: the CLIP model is public |
| Settings | none to change: `B = 2000`, `ARMS_RUN = None`, `LEP_ALLOW_MISSING = False` |
| Time | about 2.5–4 h on a free CPU runtime (measured on the laptop: 0.5–2 min per arm-seed × 82), plus about 15–30 min for copying inputs, the CLIP download and TGIF files; resumable |
| Drive space | about 100–200 MB of new files, only in `phase2_store/r3d8_mitigation/`. VM disk: about 2 GB (inputs 0.3 GB, extracted images 0.6 GB, CLIP 0.6 GB, TGIF subset) |

## Steps
1. **Drive.** Upload `aawf_r3d8_package.zip` to **My Drive → AAWF** (next to the v10 package; do not delete that one).
   * Do not touch `phase2_store`.
2. **Colab.** File → Upload notebook → `Phase2_R3D8_CPU_Mitigation.ipynb`. Runtime → Change runtime type → **CPU** → Save.
3. **Runtime → Run all**, then approve Drive access.
4. **If the runtime disconnects:** reconnect and **Run all** again.
   * Finished arms and stages are restored from Drive and skipped.
   * The lock is never recomputed differently.
5. **When the last cell prints `R3-D8 INVESTIGATION COMPLETE`:**
   * Download **My Drive → AAWF → phase2_store → r3d8_mitigation**.
   * Put it in `.\data\incoming\r3d8_mitigation\` and tell me.

## What each cell shows
| Cell | Expected |
|---|---|
| 0 | `dependencies OK: {...}` (versions recorded) |
| S | `ai_detection_module.tests_phase2 30/30`, `tests_run3 43/43`, `aawf_r3d8.tests_r3d8 16/16 passed`; package and config sha256; `writes only to: …/r3d8_mitigation` |
| I | `inputs verified: {'run3_validation': 11, 'run2_clean': 1}`; `S/C/X pairs: 119 28 55` |
| P | config sha256, `32 arms, 82 evaluations per set` |
| 0R | `pooled 0.8345 [0.7969, 0.8712]` … `check: True`. **If False, the notebook stops: send me the output** |
| LEP | `LEP images: 160 {...}`; downloads only the selected TGIF training files |
| SEL-1 | one line per arm and seed: probe-10, probe-C, PSNR, CLIP cosine, time |
| SEL-2 | `LOCKED CHOICE: <arm or None>` and the criteria table (which criterion each arm fails) |
| V | probe-R for B0 and the locked arm; `VETO PASSED: True/False/None` |
| C | `VALIDATION: CONFIRMED / INCONCLUSIVE / NOT CONFIRMED / NO CANDIDATE …` |
| X | FLUX numbers (exploratory only) |
| R | the report table, then `R3-D8 INVESTIGATION COMPLETE` |

"No candidate", "vetoed" and "not confirmed" are valid scientific results, not malfunctions.

## Outputs (`phase2_store/r3d8_mitigation/`)
| Kind | Files |
|---|---|
| Pre-registration and reproducibility | `config.json`, `config.sha256`, `stage0_reproduction.json`, `lep_selection.json` |
| Selection set results | `S/<arm>__s<seed>.json` and `.npz` (features; probe-R stored as `sealed_R_*`) |
| The lock | `selection_criteria.json`, `selection_frozen.json`, `selection_frozen.sha256` |
| Veto | `veto_probeR.json` |
| Validation | `C/…`, `confirmation.json` |
| FLUX | `X/…`, `flux_exploratory.json` |
| Report | `r3d8_report.json`, `R3D8_REPORT.md` |

## Recovery
| Problem | What to do |
|---|---|
| Disconnect or timeout | Run all again. Results already on Drive are restored and skipped |
| `checksum differs from the verified laptop record` (cell I) | Stop and send me the output. A run-3 or run-2 file on Drive is not the one that was verified |
| Stage 0 `check: False` | Stop and send me the output. Nothing else runs |
| `a DIFFERENT config.json is already stored` | Someone ran another version into the same folder. Do not delete anything; send me the output |
| `selection_frozen.json exists with DIFFERENT content` / `changed after locking` | The lock was altered. Do not delete it; send me the output |
| LEP files missing after download | Run all again (network). If it repeats, send me the output |
| Out of memory | Runtime → Restart session → Run all (resumes) |

**Not allowed:** editing `B`, `ARMS_RUN` or `LEP_ALLOW_MISSING`.
* On Colab, cell S refuses non-default values.
* The pre-registered values live in the package's `config.json`. Its sha256 is printed, stored in Drive, and checked on every resume.
