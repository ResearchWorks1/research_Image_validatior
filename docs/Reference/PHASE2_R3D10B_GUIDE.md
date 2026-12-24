# R3-D10-b v2 (erratum E1): how to run it on Colab (T4 GPU)

* Supporting, exploratory investigation: AEROBLADE-style reconstruction distance.
* **Run the v2 notebook and package only.** v1 (`93853f5c…`) is preserved for provenance and must not be run.
* Erratum: `docs/PHASE2_R3D10B_ERRATUM_E1.md`. Design: `docs/PHASE2_R3D10B_AEROBLADE_DESIGN.md` §10.
* Reconstructions exist only in memory and no images are saved.
* Unchanged: the F2 gate (0.65); CP2 and Phase 3 are NOT approved; nothing is integrated into AAWF.
* **The real LPIPS check (cell G) and the real-decoder checks (cell V) must pass before anything is scored.** The notebook stops otherwise.
* Start it yourself; it is never started automatically.

## What you need
| Item | Value |
|---|---|
| Notebook | `.\experiments\r3d10b\colab\v2\Phase2_R3D10b_T4_Aeroblade_v2.ipynb` |
| Package | `.\experiments\r3d10b\dist\v2\aawf_r3d10b_v2_package.zip` (version `phase2_r3d10b_t4_v2_erratum1`; sha256 in `dist\v2\aawf_r3d10b_v2_package.zip.sha256`) |
| Config | v2 `8e0b448a2068b778015926e507133171451c67dd283424d0628541b7f033c272` (the original v1 `cbdceb60…` is carried inside the package as `config_v1_frozen.json`) |
| Runtime | **T4 GPU** (Runtime → Change runtime type → T4 GPU) |
| Hugging Face | Accept the licences of **stabilityai/stable-diffusion-3.5-medium** and **black-forest-labs/FLUX.1-schnell** with your account. Add **`HF_TOKEN`** in Colab **Secrets** (key icon) and enable notebook access. The token is never printed or written. |
| Needs on Drive (read-only) | `phase2_store/run3_validation`, `run2_clean`, `aawf_fusion_p1` (only `S/pred_s0.npz` is read) |
| Writes | only `phase2_store/r3d10b_aeroblade_v2/`. The notebook refuses writes to any other folder, including a v1 `r3d10b_aeroblade` folder. |

## Runtime, download and storage estimates
These are estimates; the real decoders have never run on a T4 for this experiment.

| Item | Estimate |
|---|---|
| Downloads | `pip install lpips==0.1.4`, plus the LPIPS VGG16 weights (about 0.53 GB) and 4 VAE decoders (SDXL and PixArt-Σ about 0.33 GB each; SD3.5 and FLUX about 0.17–0.33 GB each). **About 1.5–2 GB in total**, mostly in cell V. |
| Time | Cells S + I take about 10 min (package self-tests, input copy and extraction). Cell V takes about 3–5 min. Scoring at native resolution, one fp32 encode/decode plus LPIPS layer 2 per variant: S (119 photos × 3 decoders × about 40 variants) about 1–3 h; C (28 photos) about 15–40 min; X (55 photos × 4 decoders × 14 variants) about 15–40 min. **About 2–5 h in total**; resumable. |
| Drive | under 150 MB (per photo and decoder: scalar distances and 32×32 patch-mean maps; about 660 small `.npz` files) |
| VM disk | about 4 GB (inputs about 1.2 GB, extracted images, HF cache about 1–1.5 GB, VGG weights) |
| GPU / RAM | one decoder in memory at a time (fp32 VAE plus VGG16, a few GB of VRAM); RAM < 8 GB |

## Steps
1. Upload `aawf_r3d10b_v2_package.zip` to **My Drive → AAWF**. Leave every other package and `phase2_store` folder unchanged.
2. Colab:
   1. **File → Upload notebook** → `Phase2_R3D10b_T4_Aeroblade_v2.ipynb`.
   2. **Runtime → T4 GPU**.
   3. Set the `HF_TOKEN` secret.
   4. **Run all**, and approve Drive.
3. If the runtime disconnects or times out: reconnect to a T4 and **Run all** again.
   - Scores are resumable per decoder and photo, and are restored from Drive.
   - Cell V re-checks the decoders in every session; they load from the HF cache, or re-download after a VM reset.
   - A verified freeze is never recomputed.
4. When the last cell prints `R3-D10-b v2 COMPLETE`: download **only** `My Drive/AAWF/phase2_store/r3d10b_aeroblade_v2/`. Put it in `.\data\incoming\r3d10b_aeroblade_v2\` and tell me.

## Expected cell outputs
| Cell | Expected |
|---|---|
| 0 | `dependencies OK: {...}`; `GPU: Tesla T4` |
| S | `30/30`, `43/43`, `16/16`, `15/15`, `aawf_f1.tests_f1 15/15`, **`aawf_r3d10b.tests_r3d10b 11/11`**; `package … aawf_r3d10b_v2_package.zip \| sha256 <v2 package sha> \| config sha256 8e0b448a…`; `writes only to …/r3d10b_aeroblade_v2` |
| I | `inputs verified: {'run3_validation': 19, 'run2_clean': 1, 'aawf_fusion_p1': 1}`; `photos S/C/X: 119 28 55 \| AAWF-F1 out-of-fold CLIP/DINOv2 rows for comparison: 4284` |
| P | `config sha256: 8e0b448a… (v2 = erratum E1 …; original v1 cbdceb60… preserved) \| primary alpha 0.05 \| diagnostic alpha 0.1` |
| G | `LPIPS layer-2 self-check OK \| device cuda` |
| **V** | Four lines `REAL VAE CHECK <sdxl_vae / pixart_sigma_vae / sd35_medium_vae / flux1_vae> \| ok True \| PSNR <about 24–35> dB \| LPIPS-2 <small positive> \| weights <hash> \| pinned hash checked True/False`, then `REAL DECODER AND LPIPS CHECKS PASSED`. The pinned hash is checked for SDXL and PixArt; for SD3.5 and FLUX the hash is recorded. |
| SC | `[score] S <decoder>: 20/119 …` progress, then `S scored … min` |
| N | `FROZEN. freeze sha256 …`; `VERDICT (training photos; exploratory): …`; then the B1 lines, the thresholds and the notes (listed after this table) |
| C | `C B1 cross (S thresholds, alpha 0.05): {...}` |
| X | `B4 FLUX (deploy bank, no FLUX AE): {...} \| FLUX-AE diagnostic AUC: …` |
| R | the report, then `R3-D10-b v2 COMPLETE: download …/r3d10b_aeroblade_v2 …` |

The N cell's detail lines are:
- `B1 cross (PRIMARY, alpha 0.05): {auc, auc_ci95, tpr, fpr, FP, TN, fpr_wilson95}`;
- `B1 cross at alpha 0.10 (DIAGNOSTIC only, not a criterion): {...}`;
- `thresholds for C / X (fixed from S): {...}`;
- the notes, including the operating-point caveat.

**Every verdict is a valid scientific outcome:** AEROBLADE-STYLE SUPPORTED (exploratory), PARTIAL (JPEG/RESIZE-SENSITIVE), KNOWN-DECODER ONLY, NOT SUPPORTED. A B1 TPR failure at α = 0.05 is a legitimate outcome of the more conservative threshold.

## Recovery
| Problem | What to do |
|---|---|
| Disconnect, timeout, new session, or the GPU quota is used up | Reconnect to a T4 and Run all (resumes). Without a T4 the notebook stops at cell G; wait for GPU availability. |
| `add HF_TOKEN in Colab Secrets` / `GatedRepoError` / 401 / 403 | Accept both licences and set the secret with notebook access, then Run all. |
| `weights sha256 … != pinned … - STOP` | Stop and send the output (wrong decoder revision). |
| `STOP: a real decoder / LPIPS check failed` or `LPIPS layer-2 self-check failed` | Stop and send the output. Nothing has been scored. |
| `checksum differs from the verified record` | Stop and send the output. Do not modify the input folders. |
| `DIFFERENT config.json` / `… changed after the freeze` / `selection_frozen.json changed after locking` | Refused: the freeze or its inputs were altered. The last message comes from the shared lock helper and refers to **freeze.json**. Do not delete anything; send the output. |
| CUDA out of memory | Restart the session and Run all (it resumes). |

**What to download:** only `My Drive/AAWF/phase2_store/r3d10b_aeroblade_v2/`. It holds:
- `config.json` / `.sha256`, `models.json`, `real_checks.json`;
- `scores/S|C|X/*.npz`;
- `S_results.json`, `verdict.json`, `freeze.json` / `.sha256`;
- `C_results.json`, `X_results.json`;
- `r3d10b_report.json`, `R3D10B_REPORT.md`.
