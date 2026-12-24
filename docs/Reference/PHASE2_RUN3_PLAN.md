# Phase 2 run 3 (`run3_validation`): technical implementation plan

**Status (2026-11-21, later): laptop implementation for the pilot is complete (see `docs/PHASE2_RUN3_MODULES.md`, `docs/PHASE2_RUN3_PILOT_GUIDE.md`, decisions in `ai_detection_module/data/resources/run3_decisions.json`). Approved changes: free T4 + free Drive, 108 validation photos, fallback edits as training candidates only. Nothing has been generated yet.** No Phase 3 training.
The approved thresholds (F gate ≤ 0.65; LaMa ≥ 30 dB; NCC < 0.60), the labels and the frozen test split (905 rows / 83 photos) stay unchanged.
Figures marked *est.* are estimates; the pilot measures them.

---------------------------------------------------------------------------------------------------------------------------------
## 0. Review of the existing implementation (what is reused, what changes)
| Component | State after run 2 | Run 3 |
|---|---|---|
| `data/remote.py`, `backup.py` (Drive store, verified upload, restore) | worked on Colab: 5 archives, 9,514 files verified on the laptop | reused unchanged. A completion check (Task 3) is added on top |
| `data/progress.py` (resumable units) | worked | reused. Adds stage status records |
| `tgif_fetch.py` | filters by **category** | adds a **photo-id filter** (T1) and logs bytes and rate |
| `tgif.py` pairing / validation | reproduces run 1 exactly | reused. D5 variation selection is applied **after** validation |
| `nonai_build.py`, `policy.py` (D1–D3, guard, fallback) | pass | reused |
| `fclass.py` (OpenSDI F builder) | isolation and source checks pass; **gate FAIL 0.863** | kept for OpenSDI as an *external* set. A new `fgen.py` builds our own F ("F2") |
| `probe.py` (raw / loader / canonical / matched) | works | reused unchanged for the gate. Two diagnostics are added (§1.6) |
| `lama.py` | convention wrong: 23.06 dB | the conventions become explicit parameters. Multi-example validation (§2) |
| Notebook stage K | outputs missing from the saved state, cause unknown (§3.1) | guarded stages, a required-outputs check and a completion check |

Run 2 is preserved as a historical record (§3.4).

---------------------------------------------------------------------------------------------------------------------------------
## 1. Task 1: our own fully AI-generated class (F2)

### 1.1 Generators (licences and availability checked on Hugging Face, 2026-11-21)
| Role | Model | Licence | HF access | Architecture | Fits Colab GPU |
|---|---|---|---|---|---|
| train/val/test | **SDXL base 1.0** (`stabilityai/stable-diffusion-xl-base-1.0`) | CreativeML Open RAIL++-M (use restrictions; research use permitted) | open | UNet latent diffusion, SDXL VAE | T4 fp16 yes; L4 comfortable |
| train/val/test | **PixArt-Σ** (`PixArt-alpha/PixArt-Sigma-XL-2-512-MS` / `-1024-MS`) | openrail++; the card states research use | open | DiT, T5-XXL text encoder | T4 if T5 runs in 8-bit or is offloaded; L4 yes |
| train/val/test | **SD 3.5 Medium** (`stabilityai/stable-diffusion-3.5-medium`) | Stability AI Community Licence (research use free) | gated, auto-approved after accepting | MMDiT, rectified flow | T4 with CPU offload; L4 yes |
| **held-out generator (test only)** | **FLUX.1-schnell** (`black-forest-labs/FLUX.1-schnell`) | Apache-2.0 | gated, auto-approved | 12B rectified-flow transformer, 16-channel VAE | T4 only with NF4/offload (slow, RAM-limited); **L4 recommended** |

**Excluded:**
* **SD 2.1:** the official `stabilityai/stable-diffusion-2-1` repository no longer responds on Hugging Face (401). Community mirrors have unclear provenance.
* **SD 1.5:** the official repository is also withdrawn, and OpenSDI already covers it.

**Rationale:**
* **Families:** three different families appear in training (UNet latent diffusion, DiT and MMDiT rectified flow), so F is not one generator's fingerprint.
* **SDXL:** it also generated the TGIF `sdxl-fr` P edits. Sharing a generator between P and F removes "generator family" as a P-vs-F shortcut;
  the classes then differ by *partial vs full* generation, which is the intended distinction.
* **FLUX held out:** our own unseen-generator test set, built through the *same* pipeline. It gives an unseen-generator test free of OpenSDI's processing shortcuts.

### 1.2 Source photos, captions and leakage control
* **Source pool:** COCO **train2017**. Every id in the following sets is excluded before selection, so OpenSDI stays usable as an external evaluation set:
  * TGIF (val2017, all splits), CocoGlide and the SuSy sample;
  * OpenSDI test entire and unstructured;
  * **OpenSDI train entire**.
  Each source photo is downloaded from `images.cocodataset.org` with its sha256, plus its COCO licence id and Flickr URL.
* **Prompt:** one of the photo's 5 COCO captions (`captions_train2017.json`), chosen by `sha256("aawf_f2|caption|<id>") mod 5`.
  The F image therefore shows the same content as its paired A photo, which also controls for a "content" shortcut.
* **One generator per photo** (proposed), chosen by hash. This keeps A:F at 1:1 and avoids several near-identical fakes of one scene.
* **Splits:** a stable hash of `coco:<id>`, salt `aawf_f2_v1`, 70/15/15 into training / validation / testing_candidate.
  * The testing_candidate part stays pending your approval and is not added to the frozen test split.
  * FLUX images are made only for a **separate** set of held-out photos: split `testing_candidate_unseen_generator`.
* **Per-image record:**
  * generator repo **and commit hash**, scheduler, steps, guidance, seed, prompt, caption index;
  * width/height requested and produced, dtype, torch/diffusers versions, GPU type, seconds;
  * the source `coco_id`, `group_id`, `paired_with`, `split_rule`.
  * Seed: `int(sha256("aawf_f2|seed|<id>|<generator>")[:8], 16)`.

### 1.3 Identical processing for A and F (the core of the shortcut fix)
Run 2 showed that OpenSDI fakes and reals differ in size (584×440 vs 640×480), JPEG quality (fakes 70–99, reals 90/96) and bytes/pixel.
F2 removes these differences **by construction**. Two policies are piloted; the pilot's measured gate decides between them (§1.5):
* **E1, "source-matched" (preferred):**
  * **Size:** F2 is generated at the source photo's exact size, rounded up to the model's multiple (8/16/64) and then centre-cropped to the exact size.
    Most COCO photos are 640×480, which PixArt-512, SD 3.5 Medium and FLUX support directly.
  * **SDXL:** its native minimum is about 768 px, so it generates at the nearest about-0.6 MP bucket and is downscaled. That resize asymmetry is **measured** separately per generator.
  * **Encoding:** F2 is saved as JPEG with **the same quantisation tables as its own source photo** (read from the source file; PIL `qtables=`) and the same chroma subsampling.
    Both images are then single-compressed with identical tables.
  * The lossless PNG master of every generated image is also kept, for re-derivation.
* **E2, "TGIF-processing-matched":** A and F2 both go through the resize and PNG chain TGIF applied to its originals, identified empirically in §1.6-SD1.
  This targets the source-domain shortcut, not only the F-vs-A shortcut.

### 1.4 Rejections (recorded, never silently dropped)
| Stage | Rule |
|---|---|
| generation | exception, OOM, empty or near-uniform output (grey std < 2, e.g. a safety-filtered black image) |
| source relation | NCC(F2, source) ≥ 0.60 (existing `fclass.verify_pair`; rules out image-to-image leakage) |
| duplicates | exact pixel MD5 duplicates within or across splits |
| encoding | E1: F2's quantisation tables must equal its source's |

Every reject keeps its full parameters and reason (D3-style quarantine).

### 1.5 Validation of F2 (thresholds unchanged)
| Check | Rule | Status if it fails |
|---|---|---|
| G1 F gate | `matched` probe AUC for F2 vs same-source A **≤ 0.65**, pooled over the training generators, n ≥ 150 per class | FAIL (no threshold change) |
| G1b per generator | the same probe per generator | reported; no per-generator threshold is approved |
| G2 metadata | shortcuts-module flags (size, format, bytes/pixel, JPEG quality) must be empty for F2 vs A | FAIL |
| G3 encoding identity | E1: 100 % of F2 files carry their source's quantisation tables | FAIL |
| G4 isolation | 0 overlap with every held-out id set; every group in exactly one split; F2 groups ∩ TGIF = ∅ | FAIL |
| G5 source relation | max NCC < 0.60 over accepted pairs | FAIL |
| G6 provenance | every row has generator, commit, seed and parameters; the source sha256 matches the downloaded file | FAIL |

### 1.6 Diagnostics (to interpret the result, not to grade it)
* **VAE round-trip control:** encode and decode the *real* A photos through each generator's VAE, with no generation. If decoded reals separate from reals on
  `hf_ratio` about as well as F2 does, the cue comes from the decoder: a genuine AI-pipeline artefact, not a storage artefact.
  The schema already labels such images *AI_REGENERATED*. **If G1 fails and this control explains it, you decide how to proceed; the 0.65 threshold is not changed by me.**
* **Equal-quality analysis:** `hf_ratio` within equal JPEG quality, as run for OpenSDI on 2026-11-21.
* **Source-domain investigation (OpenSDI vs TGIF; run 2: COCO-train A vs TGIF A = 0.76 matched):**
  * **SD1:** identify TGIF's processing of its originals. Compare about 40 TGIF originals with the same COCO val2017 files
    (size ratio, interpolation fit, crop, PNG). This is CPU-only and tiny.
  * **SD2:** re-probe COCO-train A vs TGIF A with E2 processing applied. If the gap closes, the domain cue was processing.
  * **SD3:** probe F2 (E1, E2) vs TGIF A, N, P to show how much of "F vs the rest" is dataset.
  * Results are reported; **no threshold is approved for this contrast**, so it stays BLOCKED until you set one (decision D11).
* **OpenSDI as an external evaluation set:**
  * OpenSDI_test is kept as an external set, reported per generator.
  * A per-generator format, size and JPEG-quality audit of its fake and real halves is attached to every result, because run 2 showed these differ.
  * It is never used for training.

### 1.7 Pilot, then full generation (approval checkpoint between them)
| Step | Size | Purpose |
|---|---|---|
| **Pilot** | 240 photos: 60 per generator, including 60 FLUX held-out; E1 and E2 both derived; VAE control on 60 A per VAE | measure s/image, VRAM, RAM, downloads; first gate reading (pooled 180 vs 180) |
| Checkpoint | you review the pilot gate, per-generator probes and diagnostics | **approval needed before full generation** |
| **Full F2 (T1)** | about 4,200 photos: 3,000 training / 600 validation / 600 test-candidate over the 3 training generators, plus 600 FLUX held-out | balance against T1's about 4.4k N and 4.5k P (§4) |

---------------------------------------------------------------------------------------------------------------------------------
## 2. Task 2: LaMa correction and validation
1. **Code:**
   * `LamaONNX(channel_order="bgr", ref_mask_dilate=15, ref_resize="pil_bilinear")`: the conventions become explicit, recorded parameters, not hidden constants.
   * `edit()` uses the same channel order. The mask passed to the model is dilated, and compositing stays inside the **labelled** mask's feathered alpha,
     so labels stay correct and the outside-mask-identical audit (≥ 0.999) still applies.
2. **L1 official reference:** model-card example, overall PSNR **≥ 30 dB** (approved).
   The run-2 diagnosis predicts 35.6 dB; this is re-measured, not assumed.
3. **L2 more examples (avoids overfitting to one reference image):**
   * 20 real examples: TGIF test originals + masks, and COCO train with COCO masks.
   * Each is inpainted by the ONNX model (new convention) **and** by an independent PyTorch big-lama implementation of the same weights.
     The candidate is IOPaint's TorchScript `big-lama.pt` (Apache-2.0); its provenance is checked before use.
   * Rule: **every** example ≥ 30 dB against that implementation (the same approved value, applied per example).
4. **L3 sensitivity control:** the old RGB convention on the same 20 examples must score clearly lower. This shows the test can detect the defect.
5. **Records:** the run-1 and run-2 diagnosis files stay untouched. New files: `lama_reference_v2.json`, `lama_multi_example_check.json`.
   LaMa rows stay excluded (`accepted_for_evaluation = false`) unless L1, L2 and the label audit all pass, and they stay test-only.

---------------------------------------------------------------------------------------------------------------------------------
## 3. Task 3: stage K and persistent storage
### 3.1 Investigation (findings so far)
* The final `work_state.tar` and `work_state.prev.tar` both lack stage K's outputs.
  The `.prev` tar is the state at the stage J sync (it has `leakage.json` but no `backup_index.json`), so **stage K never reached its own sync**.
* A static check of all 33 notebook code cells finds no undefined names.
  Stage K's logic, re-run on the laptop from the saved parts (`tools/rebuild_stage_k.py`), completes without error.
  The JSON writer already converts NumPy values.
* So stage K most likely raised an exception (or was interrupted) on Colab before its first write, and stage L was run afterwards.
  The deciding evidence is the stage K cell's output. **Your action:** open `MyDrive/Colab Notebooks/Phase2_Data_Infrastructure.ipynb`
  (Colab saves outputs there), and copy the stage K cell's output if it is still present.
### 3.2 Fixes
* **Guarded stages:** every stage runs inside `with STAGE("K_report"):`.
  * On success or failure it writes `reports/stage_status.json` (`ok`/`error` + traceback) and syncs **even on error**, so a failure can never be silent.
* **Required outputs:** a declared list per stage, e.g. K → the 5 files.
  A stage is "done" only if all its files exist and parse. **Stage L refuses to run** if any earlier required output is missing.
* **Stage K order:** manifests and failure records are written first, then the report. Optional fields such as disk sizes are computed defensively.
* **Final completion check (new stage Z):**
  1. Re-download the store's `work_state.tar` into a temporary folder; check that its sha256 matches.
  2. List its members and confirm every required report, manifest, failure record and dataset list is **inside the stored copy**.
  3. Confirm every dataset archive's manifest is present and matches.
  4. Write and sync `run_complete.json`.
  Only then does it print `RUN COMPLETE`. The importer and validator require `run_complete.json`.
### 3.3 Tests
* **Unit tests:** stage error recording; L refusing on missing outputs; completion check detecting a missing member in the *stored* tar; restore round trip.
* **Laptop dry runs:**
  * an injected stage K failure (must end without `RUN COMPLETE`);
  * a clean run;
  * a simulated reset → restore → resume with the same RUN_ID.
### 3.4 Preserving run 2
* `data/colab_runs/phase2_run2_clean/` keeps `work/` (as delivered), `reconstructed/` (laptop rebuild, labelled) and `analysis/` (diagnostics).
  A `README.md` and `checksums.sha256` are added; nothing is modified.
* Drive `phase2_store/run2_clean/` is never written to by run 3, which uses a new RUN_ID.
* `results/reports/PHASE2_RUN2_VALIDATION.md` and `phase2_run2_notes.md` stay as they are.

---------------------------------------------------------------------------------------------------------------------------------
## 4. Task 4: T1 scale, D5, class balance
### 4.1 T1 with D5
* **Photos:** 400 TGIF training photos, sampled by a stable hash of the COCO id and stratified by category. The run-2 pilot's 178 photos are kept as a subset.
* **D5:**
  * All 3 variations of every edit are still **validated**, and all rejects are recorded.
  * Only the variation selected by `sha256("aawf_d5|<orig>|<mask>|<variant>") mod 3` is **stored** for training.
  * The other two keep their TGIF file names, sha256, validation results and generator seed, so they stay reproducible.
* **Not touched:** validation and frozen test rows. Testing keeps all variations and is not changed.
### 4.2 Class N imbalance: analysis
* **Training now:** P 1,163 vs N 385. The ratio is **3.02**, which is exactly TGIF's 3 variations per (original, mask), measured at 3.03.
  The imbalance comes from counting P per *variation* but N per *(original, mask)*. It is not a shortage of non-AI edits.
* **D5 removes this at the source:** one stored P per (original, mask) gives P:N ≈ 1:1 by construction (T1 *est.*: P ≈ 4.5k, N ≈ 4.4k).
* **Remaining imbalances:**
  * A (TGIF) ≈ 1 per photo vs N/P ≈ 2 per photo (bbox and segm masks).
  * The 29 copy-move failures (large masks) leave large-mask N slightly under-represented. The D2 fallback set covers them, if you approve its training use.
### 4.3 Proposed remedies (Phase 3 loader; no data or test changes)
1. D5 (approved) for P:N parity.
2. A **group-balanced sampler** (equal probability per class, then per source photo), rather than duplicating rows or adding more N methods per mask.
   Near-duplicate N edits of one mask would mostly add redundancy.
3. Report class-balanced metrics (balanced accuracy, macro-F1, per-class recall). Test rows are never re-weighted or changed.
4. Optional, needs approval: use the D2 fallback rows in **training** only, to cover large masks.

---------------------------------------------------------------------------------------------------------------------------------
## 5. Task 5: run 3 execution design and resources
### 5.1 Two notebooks (same Drive store `MyDrive/AAWF/phase2_store/run3_validation/`)
| Notebook | Runtime | Stages |
|---|---|---|
| `Phase2_Run3_F2_Generation.ipynb` | **GPU (L4 recommended; T4 possible but slower)** | S store/package/GPU check → G1 photo + caption selection (deterministic; list built on the laptop) → G2 generation units (generator × batch of 20; resumable) → G3 E1/E2 derivation + rejects → archive → Z |
| `Phase2_Run3_Validation.ipynb` | CPU | S → R reuse run 2 (read-only) → A′ TGIF T1 fetch (photo-id filter, rate log) → B′ pair/validate + D5 → C → D non-AI + fallback → I2 LaMa v2 → F2 import + checks → H shortcuts and diagnostics → J leakage → K (guarded) → L → Z completion |

**Reuse (avoids repeated work):**
* The OpenSDI scan is seeded from run 2's 122 parts (saves about 24 min).
* Run 2's pilot pair/non-AI units are reused for the 178 pilot photos (identical by run 2's reproducibility result).
* Run 2's archives are restored read-only from `run2_clean/datasets/`.
* Within run 3, every unit is resumable. Raw TGIF is re-streamed only after a VM reset; its archives are not stored (size).

### 5.2 Resource estimates (*est.*; the pilot replaces them with measurements)
| Item | Estimate |
|---|---|
| **GPU pilot** | about 1 h on L4 (≈ 1.7 compute units/h → about 2 units), of which about 30 min is model download and loading |
| **GPU full F2** (4,800 images: about 4.5 s/image on L4 averaged over models) | about 6 h generation + 1 h loading ≈ **7 h L4 ≈ 12 compute units** (Colab Pro: 100 units for $9.99). On a T4: about 2.5–3× longer (about 18 h) over several sessions |
| Model downloads (per session, one model at a time, cache deleted after) | SDXL about 7 GB, PixArt-Σ (+ T5) about 11 GB, SD 3.5 M (+ T5) about 15 GB, FLUX-schnell about 34 GB of the 58 GB repo (only the needed files) |
| COCO | captions file in `annotations_trainval2017.zip` (241 MB) + about 4,800 source photos (≈ 0.8 GB) |
| CPU validation notebook | TGIF T1 about 1.8 h pair/validate + non-AI (single process) + one streaming pass of about 54 GB of TGIF training archives (rate unmeasured; run 3 logs it) + about 30 min for the rest → **about 3–4 h**, resumable over 1–2 sessions |
| VM disk | GPU about 80 GB peak (FLUX); CPU about 60 GB (streaming plus derived) |
| **Drive storage (new)** | TGIF T1 with D5 about 7.7 GB + F2 about 4.4 GB (PNG masters about 3.6 GB + E1 JPEGs + sources) + LaMa/reports < 0.5 GB ≈ **12.5 GB**, plus run 2's existing about 1.9 GB ≈ **14.5 GB**: **at the free 15 GB limit** (D12) |

### 5.3 Order of work and checkpoints
1. **CP1:** you approve this plan and decisions D1–D12 below.
2. **Laptop (me):** implement Tasks 2–5 code, tests and dry runs (no GPU, no large downloads), rebuild the package and notebooks, write the beginner guide `docs/PHASE2_RUN3_COLAB_GUIDE.md`.
3. **Colab (you):**
   * GPU notebook in **pilot mode** (about 1 h).
   * CPU notebook stages S, I2, the stage K/Z tests and SD1 (about 30 min; no TGIF expansion yet).
4. **CP2:** I analyse the pilot; you approve (or not) the full F2 generation and the T1 expansion.
5. **Colab (you):** full F2 (about 7 h of L4, resumable) and the CPU notebook's full run.
6. Import → validator v2 (adds the F2, LaMa v2 and completion criteria) → `PHASE2_RUN3_VALIDATION.md`.

---------------------------------------------------------------------------------------------------------------------------------
## 6. Decisions requiring your approval
| # | Decision | Proposal |
|---|---|---|
| D1 | Training generators | SDXL base 1.0, PixArt-Σ, SD 3.5 Medium |
| D2 | Held-out generator | FLUX.1-schnell, test only (own pipeline) |
| D3 | Gated models | You accept the SD 3.5 Medium and FLUX.1-schnell licences on Hugging Face and create a **read** token (Colab secret `HF_TOKEN`) |
| D4 | GPU tier | Colab Pro with L4 (about 14 compute units in total). Alternative: free T4 over several days |
| D5 | One generator per source photo | yes (A:F = 1:1) |
| D6 | Caption rule | 1 of 5 COCO captions by hash, unmodified |
| D7 | Processing policy | pilot both E1 and E2; you choose after the pilot, on measured results |
| D8 | If G1 fails and the VAE control attributes the cue to the decoder | decided by you after the pilot; the threshold stays 0.65 unless you decide otherwise |
| D9 | LaMa independent reference | IOPaint TorchScript big-lama (Apache-2.0), provenance-checked; per-example ≥ 30 dB on 20 examples |
| D10 | Class balance | D5 + group-balanced sampler + balanced metrics; optional training use of the D2 fallback rows |
| D11 | Source-domain contrast | no threshold now: report only (BLOCKED) until you set one |
| D12 | Storage | Google One 100 GB, **or** stay in free Drive by not archiving T1 change maps (≈ 2.5 GB; re-computable) |
| D13 | T1 validation split | keep the run-2 validation photos (108), or the full validation split (341 photos, +6.6 GB; needs D12 = Google One) |
| D14 | F2 test-candidate rows | stay pending, not added to the frozen test split, until a separate approval after run 3 validation |
