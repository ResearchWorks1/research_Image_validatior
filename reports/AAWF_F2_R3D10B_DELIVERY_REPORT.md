# AAWF-F2 verification completion and R3-D10-b delivery (2026-11-27)

**Laptop verification only.** Every number produced on the laptop comes from a simulated store: 30 training photos, one seed, pseudo-validation from training photos, and, for R3-D10-b, stand-in decoders. **None of it is a scientific result.**

These items are unchanged: CP2 (not approved), Phase 3 (not started), the 0.65 F2 gate, the frozen configurations and the acceptance criteria. No images were generated, no Colab run was started and no blockchain work was done.

## 1. Execution interruption (Priority 1)

* **Cause.** The earlier fresh run stopped during the **TGIF orig download**, not during F2 computation.
  - To reach the `bottle` and `toaster` categories (positions 43–44 in the tar), `tgif_fetch` streams `orig_training.tar.gz` through about 4.8 GB.
  - It writes no file while it passes unselected categories, so the run looks stalled for 10–15 minutes.
  - Measured this time: 1141 s at about 4.2 MB/s.
* **Memory is not the limit.** Measured peak RSS of the whole process tree is **0.77 GB** in both F2 scenarios, against about 4.8 GB free.
* **Direct PowerShell execution is practical and was used.** Both F2 scenarios and all R3-D10-b scenarios ran as ordinary processes. The long ones were launched with `Start-Process`, independent of Claude Code's background-job manager.
  - The memory-pressure protection was **not** disabled or changed.
  - A Colab verification notebook was therefore not needed.
* **Runbook:** `docs/AAWF_F2_LAPTOP_VERIFICATION_RUNBOOK.md`. It covers commands, venv, working directory, logs, expected messages, memory, stopping and recovery.

## 2. AAWF-F2 verification (Priority 2): all PASS

Starting point: the valid simulated store `experiments/aawf_f2/laptop/sim_v2/` (freeze `f4f76f52…`, matching its `.sha256`; S and C complete; TGIF and the report missing).
- Backup before any run: `experiments/aawf_f2/laptop/evidence/sim_v2_p2_before_resume/` plus its `.sha256` (26 files).
- The old `laptop/sim/` store contains a deliberately tampered freeze from an earlier test. Do not use it.

| Scenario | Result | Key evidence |
|---|---|---|
| **Resume after a wiped VM**, completing the interrupted **TGIF** and **report** stages | **PASS** (12/12 checks; 32.1 min; peak 0.77 GB) | See the list below |
| **Altered F1 feature file** (`features/S/clean__s0.npz`, one byte appended) on an **isolated copy** `sim_tamper_f1/` | **PASS** (9/9 checks; 10.6 min; peak 0.77 GB) | See the list below |

**Wiped-VM resume, in detail:**
- `resumed from Drive: 26 files`.
- Freeze read and verified in 0.0 min, not recomputed.
- No `nested F2 done` line and no `[E4] S/C` lines, so there was no refit and no remeasurement.
- C was re-evaluated with the frozen model. Its output is byte-identical, so the store copy was not rewritten.
- TGIF: 80 photos (40 sd2-fr, 40 sd2-sp), giving `E_results.json`.
- `AAWF-F2 PILOT COMPLETE`, and Drive matches the VM.
- **All 26 original files are byte-identical, with unchanged mtimes.** The only new files are `features_op/E/clean__measop.npz`, `E_results.json`, `f2_report.json` and `AAWF_F2_REPORT.md`.

**Altered F1 file, in detail:**
- Refused at cell 2 (inputs): `aawf_fusion_p1/features/S/clean__s0.npz: checksum differs from the verified record`.
- This happened before the config, measurement and fitting cells.
- The isolated store's `aawf_fusion_p2` is unchanged, and sim_v2 is unchanged.

Across all runs:
- The evidence hashes were identical before and after. This covers 3,301 files: `data/incoming/aawf_fusion_p1`, `aawf_fusion_p1(1)`, `r3d9_aligned`, the F1 smoke store, `data/colab_runs/aawf_f1_review`, the F2 dist/code/notebook, `reports/`, plus size and mtime for all of `data/colab_runs` and `data/incoming`.
- The read-only folders of the simulated store were unchanged.

Earlier runs, kept for completeness: fresh (freeze `f4f76f52…`, `dryrun_logs/f2_fresh.log`); bad run-3 input refused and tampered freeze refused (`dryruns_f2.log`).

**Findings to note (no code change made, package kept at `027a427e…`):**
1. **C and E are re-evaluated on every resume.** `evaluate_set` and `evaluate_E` have no skip.
   - This is inference with the frozen model only: no fitting or selection.
   - It is deterministic, and the C bytes were verified identical.
   - Cost is seconds for C. For E it includes the TGIF download, but only if the VM was wiped.
2. **On Colab, the TGIF orig download can look stalled for 10–20 min.** Do not interrupt it. If the TGIF stage fails, it records `E_failed.json` and the primary results are unaffected.

**What the laptop did differently from Colab:**
- The harness copied the real F1 Colab TGIF E features into the *simulated* F1 store, so the F2 E stage ran end to end. Only `features/E/clean__meas.npz` and `clean__s0.npz` were copied, after checking them against the `inputs.json` checksums.
- S features came from the laptop smoke run, so the E numbers are mixed-provenance pseudo values.

**Logs:** `experiments/aawf_f2/laptop/dryrun_logs/` contains `f2_resume_wiped.{log,summary.json,console.txt}` and `f2_tamper_f1.{log,summary.json,console.txt}`.

**Harness changes** (laptop tools only, not in the package):
- `dryrun_notebook_f2.py` gained the optional `F2_DRY_E_FROM` and `F2_TAMPER_REL` switches (defaults unchanged).
- `run_f2_scenario.py` is new.

### Delivered for the full Colab CPU run (unchanged)
* Package: `experiments/aawf_f2/dist/aawf_f2_package.zip`, sha256 **`027a427e3e012ec5d8414704ec6af079af3be10c8b6f24cbce938af34f448703`**. It has 89 members, all verified, and config `ec927882…`.
* Notebook: `experiments/aawf_f2/colab/AAWF_F2_CPU_RobustFusion.ipynb` (sha256 `c5e5cb3c…`).
* Guide: `docs/AAWF_F2_GUIDE.md`. It writes only to `phase2_store/aawf_fusion_p2`.

## 3. R3-D10-b (Priority 3)

| Step | Result |
|---|---|
| Automated tests | **8/8 PASS** after one **test-fixture** fix (below). Real LPIPS: NOT RUN on the laptop (not installed); it is checked by the Colab self-check cell. |
| Stand-in smoke + notebook verification (`experiments/r3d10b/laptop/`) | Four scenarios, **all PASS**. See the list below this table. |
| Package build | `experiments/r3d10b/dist/aawf_r3d10b_package.zip`, sha256 **`93853f5c3fb2b52cebd58058cf680d084c5f35cbaa51e3f0fe97e119dea46142`**. 87 files (86 verified members plus the info file); expected tests 30/43/16/15/15/8; config `cbdceb60…` (unchanged). |
| Base packages (pinned) | v10 `da29f93c…`, R3-D9 `28c2a219…`, F1 `9ca52f8f…` (byte-identical members), R3-D8 `e97d2459…` |
| Notebook | `experiments/r3d10b/colab/Phase2_R3D10b_T4_Aeroblade.ipynb` (sha256 `06bb9b2d…`), **T4 GPU**, needs `HF_TOKEN` (SD3.5 and FLUX licences) |

**The four R3-D10-b dry-run scenarios:**
- **Fresh:** every cell ran (laptop DEPS stub only), followed by freeze, C, report, `R3D10B COMPLETE`, 4.3 min.
- **Wiped-VM resume:** 0 files rewritten, no rescoring, freeze `27b8c956…` identical.
- **Tampered freeze:** refused at the freeze cell (`changed after locking`), before any analysis.
- **Altered F1 input:** refused at the inputs cell.

**Corrections made during verification:**
* **Test-fixture fix (`tests_r3d10b.py`):** the planted-distance test failed deterministically. In its "supported" case, authentic distances are now tied, and the frozen τ rule never flags ties. The null case is unchanged. Criteria, config and runner code are untouched.
* **My own driver check:** the tamper check first graded the correct refusal as FAIL because it looked for the wrong wording. It was corrected and the saved log re-graded; the run was not repeated (`r3d10b_summary.log`).

**Decision needed before the Colab run: R3-D10-b B1 has limited power by construction.** The frozen threshold uses α = 0.10 (cross-fitted, finite-sample), and B1 requires held-out FPR ≤ 0.10. The expected held-out FPR is about k/(n+1), which is just under 0.10. On about 60–73 primary photos, the observed FPR therefore exceeds 0.10 roughly half the time even for a perfect detector. Planted data with AUC 1.0 failed B1 in 3 of 6 seeds (FPR 0.117–0.15).

I have **not** changed the frozen config. The options are yours:
- (a) run as frozen and interpret a B1 FPR failure with this caveat;
- (b) approve an erratum before the run, for example α = 0.05 for τ with the FPR ≤ 0.10 limit kept, or judging the FPR clause by its point estimate with the Wilson interval reported.

The KNOWN-DECODER and B2/B3 FPR-increase clauses are affected less, because they use differences or the same rule.

Minor note: `recon.release()` deletes only its local references, so callers keep the model alive until the next `get_ae`. GPU memory is freed one decoder later than intended. This matters little on a T4 with about 0.3 GB per VAE, so I left it unchanged.

## 4. Not done, by instruction

No full VAE experiment was run locally, and no Colab experiment was started. No evaluation images were generated. The 0.65 gate was not modified. CP2 was not approved and Phase 3 was not started. There was no blockchain work. The memory-pressure protection was left enabled.
