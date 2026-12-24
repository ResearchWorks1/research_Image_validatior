# Phase 2 run 3 pilot: step-by-step (free Colab T4 + free Google Drive)

> **Public clone note:** This is a historical runbook for the original research
> environment. The referenced Colab package, generated manifests, and prior
> Drive data are not included. See [`RUNNING_RESEARCH.md`](RUNNING_RESEARCH.md)
> before attempting a run.

**This runs the 240-photo pilot only.**
* The notebooks refuse full generation (`PILOT_ONLY = True` is enforced).
* No training. The frozen test split, labels and thresholds are not changed.
* Order: **Part A → B → C → D → E → F.** Times are *estimates*; the pilot measures the real values.

## Part A. One-time Hugging Face setup (about 10 min, browser)
Two of the four models are "gated": you must accept their licence with your own account before they can be downloaded.
1. Sign in at https://huggingface.co, or create a free account.
2. Open https://huggingface.co/stabilityai/stable-diffusion-3.5-medium.
   * Read the **Stability AI Community License**. Fill in the short form and click the agree / access button.
   * Access is granted automatically; the page then shows the files.
3. Open https://huggingface.co/black-forest-labs/FLUX.1-schnell and do the same (licence: Apache-2.0).
4. **Create a read token:**
   1. Profile picture → **Settings → Access Tokens → Create new token**.
   2. Choose token type **Read**, name it e.g. `colab-aawf`, and create it.
   3. Copy the token (it starts with `hf_`).
5. **Store it only in Colab Secrets** (Part C, step 4).
   * **Never** paste it into a notebook cell, a chat, a document, an e-mail or Git.
   * The notebooks never print it. They print only `token present: True`.
6. If a token is ever exposed: Hugging Face → Settings → Access Tokens → **Delete**, then create a new one.

SDXL, PixArt-Σ and CLIP are not gated.

## Part B. Upload the new files (5 min)
1. In Google Drive, open **My Drive → AAWF**.
   * Delete the old `aawf_colab_package.zip`, and any `aawf_colab_package (1).zip`.
   * Empty the Drive **Bin**.
2. Upload `.\dist\aawf_colab_package.zip` to **My Drive → AAWF**.
   * Version `phase2_v7_run3`. Its sha256 is in `dist\aawf_colab_package.zip.sha256`.
3. Do **not** delete or change `My Drive/AAWF/phase2_store/run1…` or `run2_clean`. The pilot only reads `run2_clean`.
4. You will open these two notebooks in Colab with **File → Upload notebook**:
   * `.\colab\Phase2_Run3_GPU_F2_Pilot.ipynb`
   * `.\colab\Phase2_Run3_CPU_Pilot.ipynb`

## Part C. GPU notebook (about 1.5–3 h on a free T4; it can be split over several sessions)
1. https://colab.research.google.com → **File → Upload notebook** → `Phase2_Run3_GPU_F2_Pilot.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. Do not edit any setting. `RUN_ID = "run3_validation"` is fixed.
4. Add the token:
   1. Click the **key icon** (Secrets) in the left sidebar → **Add new secret**.
   2. Name: `HF_TOKEN`. Value: paste the token.
   3. Switch **Notebook access** on.
5. **Runtime → Run all.** Approve the Google Drive pop-up with the same account as before.
6. **Expected output, in order:**

| Cell | You should see |
|---|---|
| 0 | `GPU: Tesla T4, 15360 MiB`; RAM about 12.7 GB; the pip install finishing |
| S | `tests_phase2 30/30 passed`; `tests_run3 30/30 passed`; `store write test: {... 'verified': True}`; `no saved state for this run id: starting fresh` |
| token | `model access: {... all 'ok'}`; `token present: True (value not shown)`. If you see `NO ACCESS` → repeat Part A for that model |
| Settings | the pilot counts (60 per generator) and the library versions |
| G1 | `240 sources, … MB` |
| G0 | `shared: [...]` lines (which models share identical weight files); `models with errors: []` |
| G2 | per generator: `downloaded {...}`, `encoded 60 prompts {...}`, `denoiser loaded {...}`, 6 × `unit k: made 10 ...`, `VAE control 60 images`, then `-> ok` |
| G3 | metric summaries; `derivation rejects: N` (any rejects are recorded) |
| K | `generator_status`, `made_by_generator_split`, `e1_qtables_match_fraction: 1.0`, `storage_GB`. The saved report also records the actual dtypes per model and the invalid (non-finite / blank) output counts (R3-D16) |
| Z | **`GPU PILOT COMPLETE: run the CPU notebook next.`** |

7. **If FLUX fails** (the riskiest model on a T4):
   * An error is recorded and the notebook continues. Z then says `NOT COMPLETE`, which is a correct result.
   * If the whole session crashes ("Your session crashed after using all available RAM"): reconnect and **Runtime → Run all**.
     The crash is recorded and FLUX is skipped.
   * **Do not** change anything to force it. Tell me, and we decide together (decision D15).
8. **If Colab disconnects or the GPU time limit is reached:**
   * Reconnect, re-add nothing (the secret stays), and **Runtime → Run all**.
   * Finished generators are restored from Drive and skipped.
   * Free T4 time is limited per day. If you cannot reconnect to a GPU, continue the next day.

## Part D. CPU notebook (about 45–75 min)
1. **File → Upload notebook** → `Phase2_Run3_CPU_Pilot.ipynb`. **Runtime → Change runtime type → CPU → Save.**
2. **Runtime → Run all.** Approve Drive.

| Cell | You should see |
|---|---|
| S | both test suites passed; store write test verified |
| R | `seeded: {'pair': 12, 'nonai': 3, 'nonai_fallback': 1, 'opensdi_scan': 122}` and restored archive counts (read-only from `run2_clean`) |
| A | `TGIF rows: …` after about 15–20 min of download; MB/s rates (measured) |
| F2 | `GPU run complete: True` and the F2 row counts |
| SD1 | a fit table and `E2 spec: ...` or `NOT IDENTIFIED` (both are valid results) |
| H3 | `F GATE (pooled, E1, matched): {'probe_auc': …, 'ci95': […], 'point_status': PASS/FAIL, …}` (training generators only, **exploratory**: R3-D21); per-generator AUCs with CIs; `SDXL downscaled vs crop-only (AUC): …` (R3-D17); `FLUX (held out, exploratory only): …` (never used for decisions); source-domain AUCs |
| I2 | `L1 run-3 conventions: … dB`; `L2: {'n_examples': 20, 'passed': …}`; `LaMa validation passed: …` |
| FB2 | about `{'candidate': 7, 'not_candidate': 22, …}` |
| J | `... 'ok': True` |
| L/Z | **`CPU PILOT COMPLETE`** |

A FAIL in H3 or I2 is a **measurement, not a malfunction**. The notebook continues and reports it.

## Part E. Send me the results
* In Drive, right-click **My Drive → AAWF → phase2_store → run3_validation** → Download.
* Put the zip(s) in `.\data\incoming\` and tell me.
* I import it with the same checksum verification as run 2 and write the pilot validation report.
* If the Z cell of either notebook says NOT COMPLETE, send it anyway; the stored `stage_status.json` explains why.

## Rules recorded for this pilot (2026-11-21)
* FLUX.1-schnell is evaluation-only: no preprocessing, policy, threshold or model decision may use FLUX results. Its pilot photos are excluded from the final cross-generator evaluation.
* The pilot's 180 training-generator pairs are exploratory. The decision-grade gate is computed later on non-pilot photos.
* FLUX runs 4-bit (NF4) and every model runs fp16. Both are recorded as possible confounders.
* A failing generator is recorded, never replaced.
* Names: **TGIF-D5** = TGIF variation selection (training only); **F2-D5** = one generator per F2 photo.

## Part F. What not to do
* Do not start full generation (the notebook refuses it anyway).
* Do not start Phase 3 training.
* Do not edit thresholds, labels or the frozen test split.
* Do not paste the token anywhere except Colab Secrets.

## Storage and time (estimates, to be replaced by the pilot's measurements)
| Item | Estimate |
|---|---|
| Model downloads (one at a time, cache deleted after each) | SDXL 7 GB, PixArt-Σ 22 GB (T5 in fp32), SD3.5-M 16 GB, FLUX 34 GB, CLIP 0.6 GB |
| VM disk peak | about 40 GB (FLUX); a T4 runtime has about 70–80 GB free |
| GPU time | SDXL about 20 min, PixArt about 10 min, SD3.5-M about 15–20 min, FLUX about 20–45 min (NF4 on T4), plus 10–30 min of downloads |
| New data on Drive | about 0.5–1 GB (pilot images, VAE control, sources, E2) |
