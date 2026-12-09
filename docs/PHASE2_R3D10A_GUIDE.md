# R3-D10-a low-level trace investigation (supporting): how to run it on Colab (CPU)

* Exploratory, and independent of AAWF-F1: either can run first.
* No VAE or generator is run, and no image is generated.
* Unchanged: CP2 and Phase 3 NOT APPROVED; the F2 gate stays 0.65.
* Design: `docs/PHASE2_R3D10_LOW_LEVEL_TRACE_DESIGN.md` (v2 + §11 final corrections).

## What you need
| Item | Value |
|---|---|
| Notebook | `.\experiments\r3d10a\colab\Phase2_R3D10a_CPU_LowLevelTrace.ipynb` |
| Package | `.\experiments\r3d10a\dist\aawf_r3d10a_package.zip` (version `phase2_r3d10a_cpu_v1`; sha256 in `dist\aawf_r3d10a_package.zip.sha256`) |
| Frozen config | sha256 `cfe1475519ae354394e5ba03e173980306855b5b33c4bcdc88fb87d90bc3fbc0` |
| Needs on Drive (read-only) | `phase2_store/run3_validation`, `phase2_store/run2_clean` |
| Runtime | **CPU** (standard, free). No GPU, no HF token, no model downloads |
| Time | about **1.5–3 h**, resumable per photo and stage |
| Drive | about 100–150 MB, only in `phase2_store/r3d10a_lowlevel/` |
| VM disk | about 1.5 GB; RAM < 3 GB |

## Steps
1. Upload `aawf_r3d10a_package.zip` to **My Drive → AAWF**.
2. Colab:
   1. **File → Upload notebook** → `Phase2_R3D10a_CPU_LowLevelTrace.ipynb`.
   2. **Runtime → Change runtime type → CPU**.
   3. **Run all**, and approve Drive.
3. If the runtime disconnects: **Run all** again; it resumes.
4. When the last cell prints `R3-D10-a COMPLETE`:
   * download **phase2_store → r3d10a_lowlevel**;
   * put it in `.\data\incoming\r3d10a_lowlevel\` and tell me.

## What each cell shows
| Cell | Expected |
|---|---|
| 0 | `dependencies OK` |
| S | `30/30`, `43/43`, `16/16`, `15/15`, `aawf_r3d10a.tests_r3d10a 10/10`; package and config sha256; `writes only to …/r3d10a_lowlevel` |
| I | `inputs verified: {'run3_validation': 19, 'run2_clean': 1}`; `photos S/C/X: 119 28 55`; `feature dims: {'R1': 30, 'R2': 39, 'S1': 30, 'F1': 38, 'T1': 15, 'D8': 33}`; the 8 conditions; `permutations: 999` |
| P | config sha256 `cfe14755…fbc0` |
| F | `[features] S: 10/119 photos …` every 10 photos, then `S features ready` |
| N | per seed `M1 … M2a … M2b … M2c … M4 Vn … M5 … perm p …`; `FROZEN. freeze sha256 …`; `VERDICT (training photos, nested): …` with qualifiers, failed criteria, Holm and the matching summary (matched / unmatched / by generator) |
| C | per-seed M1 and M4 (**exploratory second look**) |
| X | FLUX (exploratory) |
| E | TGIF global and mask-local results (exploratory, isolated). If the masks cannot be fetched, only the global part is reported |
| R | the report, then `R3-D10-a COMPLETE` |

## Outputs (`phase2_store/r3d10a_lowlevel/`)
| Kind | Files |
|---|---|
| Configuration | `config.json`, `config.sha256` |
| Features | `features/<S\|C\|X>/<group>.npz` and `<group>.match.json` (matching records) |
| Results and verdict | `S_results.json` (M1–M12, matching report, permutation null, criteria), `verdict.json` |
| Final models | `models/final.pkl` |
| Lock | `freeze.json`, `freeze.sha256` |
| Exploratory | `C_results.json`, `X_results.json`, `E_results.json` or `E_failed.json` |
| Report | `r3d10a_report.json`, `R3D10A_REPORT.md` |

## Recovery
| Problem | What to do |
|---|---|
| Disconnect, timeout or new session | Run all again (resumes) |
| `checksum differs from the verified laptop record` | Stop and send the output |
| `DIFFERENT config.json` / `… changed after the freeze` / `frozen final models changed` / `selection_frozen.json changed after locking` | Refused: the freeze or its inputs were altered. The last message refers to **freeze.json**. Do not delete anything; send the output |
| TGIF download fails | Already isolated; the run continues |
