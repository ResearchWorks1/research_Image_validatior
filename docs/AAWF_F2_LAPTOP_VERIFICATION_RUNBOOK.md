# AAWF-F2 laptop verification: running the dry-run scenarios from a plain PowerShell terminal

Laptop verification only. Simulated store, 30 training photos, seed 0, pseudo-validation. **Nothing produced here is a scientific result.**

These steps do not change the scientific code, the frozen configuration (`ec927882…`), or the package (`027a427e…`).

## What runs

| File | Role |
|---|---|
| `experiments/aawf_f2/laptop/dryrun_notebook_f2.py` | The existing harness. It executes the real notebook cells of `AAWF_F2_CPU_RobustFusion.ipynb` against a simulated Drive store. |
| `experiments/aawf_f2/laptop/run_f2_scenario.py` | A wrapper that runs one scenario as an ordinary process. It adds a timestamped log, peak-RAM sampling, before/after hash manifests and PASS/FAIL checks. |

The wrapper needs no Claude Code background job manager. Close Claude Code if you like; the run continues on its own.

Since 2026-11-27 the harness has two optional, backward-compatible switches:
- **`F2_DRY_E_FROM`** (or wrapper `--e-from`) copies the real AAWF-F1 TGIF E features into the simulated F1 store. Only `features/E/clean__meas.npz` and `clean__s0.npz` are copied, after checking them against the `inputs.json` checksums. This lets the E stage run end to end.
- **`F2_TAMPER_REL`** (or wrapper `--tamper-rel`) chooses which F1 file the tamper test alters.

## Requirements

* **Python:** `.\.venv\Scripts\python.exe` (3.11.9). Never use bare `python` or `py`, which resolve to 3.13.
  No installs are needed: numpy, opencv, scikit-learn, scipy, torch-cpu, transformers and psutil are already in the venv.
* **Working directory:** `.\experiments\aawf_f2\laptop`
* **Memory (measured):** peak resident memory is about 0.8 GB for the whole process tree. See the table at the end for the exact figures per scenario.
  - Keep at least 2 GB free before starting.
  - Run one scenario at a time.
* **Disk:** about 1.7 GB per simulated root. sim_v2 is already present; an isolated tamper copy is about 0.55 GB.
* **Network (resume scenario only):** the TGIF stage streams sd2-sp, sd2-fr and orig from the official imec share, roughly 0.5–1.5 GB streamed and about 0.45 GB kept.
* **Time:** about 10 min of package self-tests every run (`tests_f2` alone takes about 7 min of CPU), plus the TGIF download for the resume scenario.

## Commands (PowerShell 5.1)

```powershell
cd .\experiments\aawf_f2\laptop
$PY = ".\.venv\Scripts\python.exe"
```

**1. Resume after a wiped VM, completing TGIF and the report** (runs on the valid store `sim_v2`):

```powershell
& $PY -u run_f2_scenario.py resume_wiped --sim "$PWD\sim_v2" --e-from .\data\incoming\aawf_fusion_p1
```

**2. Altered F1 feature file is refused.** This runs on a NEW isolated copy; sim_v2 is never touched. The target folder must not exist yet.

```powershell
& $PY -u run_f2_scenario.py tamper_f1 --sim "$PWD\sim_tamper_f1_b" --isolate-from "$PWD\sim_v2" --tamper-rel features/S/clean__s0.npz
```

**Detached variant.** This survives closing the terminal or Claude Code; use it for the long resume scenario:

```powershell
Start-Process -FilePath $PY -WorkingDirectory $PWD -WindowStyle Hidden -PassThru `
  -ArgumentList '-u','run_f2_scenario.py','resume_wiped','--sim',"$PWD\sim_v2",'--e-from','.\data\incoming\aawf_fusion_p1' `
  -RedirectStandardOutput dryrun_logs\f2_resume_wiped.console.txt -RedirectStandardError dryrun_logs\f2_resume_wiped.console.err.txt
Get-Content dryrun_logs\f2_resume_wiped.log -Wait -Tail 20      # follow; Ctrl+C stops following only, not the run
```

## Logs (persistent)

`experiments/aawf_f2/laptop/dryrun_logs/` contains:
- `f2_<scenario>.log`: the timestamped full log, including all harness output.
- `f2_<scenario>.summary.json`: the checks, peak RSS, the files written to the store, and any evidence differences.
- `f2_<scenario>.console*.txt`: raw stdout/stderr (useful if the wrapper itself crashed).

Starting a scenario again overwrites its own log, so copy a log first if you want to keep it.

## Expected completion messages

* **resume_wiped:**
  - `resumed from Drive: 26 files`
  - `FROZEN. freeze sha256: f4f76f52…` (read from the store, not recomputed)
  - `TGIF photos: {'sd2-fr': 40, 'sd2-sp': 40}`
  - `AAWF-F2 PILOT COMPLETE`
  - `RESULT resume_wiped | stopped at None`
  - every `CHECK PASS`, ending with `SCENARIO resume_wiped: PASS`
* **tamper_f1:**
  - `*** cell 2 raised AssertionError: aawf_fusion_p1/features/S/clean__s0.npz: checksum differs from the verified record`
  - every `CHECK PASS`, ending with `SCENARIO tamper_f1: PASS`

A failing check prints `CHECK FAIL <name>`, and the last line is `SCENARIO …: FAIL [names]`. In that case, send the `.log` and `.summary.json`.

## Stopping safely and recovering

* **To stop:** close the window or Ctrl+C. For a detached run, use `Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? CommandLine -like '*run_f2_scenario*'` to find it, then `Stop-Process -Id <pid>`. Child processes may need the same treatment.
* **Stopping is safe at any point:**
  - Every store write is atomic (tmp file, then `os.replace`) and copied to the store only after its hash is verified.
  - The freeze is write-once (`M8.write_lock`), and on resume it is only read and verified (`require_freeze`).
  - Read-only inputs are verified by checksum and never written.
* **To recover:** simply run the same command again. The resume scenario wipes the simulated VM folders (`f2_out`, `f2_inputs`, `f2_raw`, `f2_code`) and rebuilds them from the store, which is exactly a wiped-VM resume. A half-written `.tmp` file is ignored.
* **Untouched backup of the valid store** (made before the first resume): `experiments/aawf_f2/laptop/evidence/sim_v2_p2_before_resume/`, plus `sim_v2_p2_before_resume.sha256`. To restore, copy it back over `sim_v2/colab_sim/phase2_store/aawf_fusion_p2/`.
* **Never** start two scenarios on the same `--sim` root at the same time.

## Measured runs (2026-11-27)

| Scenario | Result | Duration | Peak RSS |
|---|---|---|---|
| tamper_f1 (isolated copy, `features/S/clean__s0.npz`) | PASS, refused at the inputs cell | 10.6 min | 0.77 GB |
| resume_wiped (sim_v2; TGIF 80 photos + report) | PASS, 12/12 checks | 32.1 min, of which the TGIF orig stream took 19 min | 0.77 GB |

During the TGIF orig stream, no file is written for 10–15 min while the tar passes unselected categories. This is normal; do not stop the run.

Details: `results/reports/AAWF_F2_R3D10B_DELIVERY_REPORT.md`.

R3-D10-b uses the same approach: `.venv\Scripts\python.exe -u experiments\r3d10b\laptop\run_r3d10b_dryruns.py`, which writes logs to `experiments\r3d10b\laptop\dryrun_logs\`. It takes about 14 min for 4 scenarios.
