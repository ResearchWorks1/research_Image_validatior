# Bridging dataset: computing options (comparison only)

**Status:** comparison only.
* No account created, no service purchased, nothing downloaded or generated.
* **Standing constraint:** no Colab. Any option below needs your approval, and Colab would need the constraint to be lifted explicitly.

## 1. Workload anchor (from recorded runs; no new measurement)

| Source | Figure | Type |
|---|---|---|
| `reports/PHASE2_RUN3_PROGRESS.md` | FLUX median generation **5.4 s per image** (T4, NF4 transformer, fp16, 4 steps) | measured |
| `docs/PHASE2_RUN3_PILOT_GUIDE.md` | per-generator pilot time on a free T4: SDXL about 20 min, PixArt about 10 min, SD3.5-M about 15–20 min, FLUX about 20–45 min, plus 10–30 min of downloads | recorded estimate |
| `docs/PHASE2_RUN3_PLAN.md` | about **4.5 s per image** on an L4, averaged over models; 4,800 images ≈ 6 h generation + 1 h loading | planned estimate |

**Implication.** The bridging design (3 sources × generators and editors × several hundred photos) means thousands to tens of thousands of generations and inpaintings. At these rates that is **tens of GPU-hours**. The exact size follows from the research team's targets (D7).

## 2. Options

| # | Option | Fits the no-Colab rule? | Reproducibility and provenance | Data governance | Cost and effort | Main risks |
|---|---|---|---|---|---|---|
| 1 | **Laptop CPU only** | yes | full control | best (nothing leaves the laptop) | no cost; **impractical speed**: diffusion on CPU is far slower than a GPU (not measured here) | only a tiny smoke test is feasible; FLUX/SDXL memory needs may exceed the laptop's RAM |
| 2 | **Laptop GPU** (if one exists) | yes | full control | best | no cost | **unknown whether the laptop has a suitable GPU or enough VRAM.** The user can check with `! nvidia-smi` (not run here) |
| 3 | **Institutional HPC / university GPU cluster** | yes | full control (containers, pinned versions) | good: the data stays inside the institution; usage rules apply | usually low or no cost; an account and a queue | access approval lead time; storage quotas; job-time limits |
| 4 | **Commercial cloud GPU VM** (for example AWS, GCP, Azure, or GPU-rental providers) | yes (not Colab), if approved | full control (own VM, pinned images) | moderate: data is uploaded to a third party. Only licensed public sources (COCO, TGIF training) may go there, never restricted data | pay-per-hour; account and billing setup | cost control; account governance; the provider's data-processing terms |
| 5 | **Collaborator's or lab workstation with a GPU** | yes | good, if the environment is pinned | depends on the owner's machine and agreement | low; coordination | availability; environment drift; access agreement |
| 6 | **Hosted image-generation APIs** (commercial endpoints) | yes (not Colab) | **weak**: model versions, seeds and samplers are often not pinned or reproducible; provenance is incomplete | images and prompts go to the provider; the terms may restrict research use or redistribution | per-image pricing | does not meet the provenance rules (generator commit, seed, parameters per image) of the existing pipeline |
| 7 | **Colab** (as used for run 3) | **no**: excluded by the standing constraint | as before (pinned notebooks) | Google Drive storage | known cost (compute units) | only if you lift the constraint |

## 3. Assessment

**Requirements any option must meet:**
* pinned model versions (commit or revision) and per-image seed and parameter logging, as in the run-3 F2 pipeline;
* no restricted data on the compute resource;
* licensed model weights (each generator's licence is still **to verify**);
* the outputs hash-manifested and transferred back intact;
* the integrity checker run on return.

**Ranking under these requirements (no decision made):**
1. **Option 3, institutional GPU,** is the best fit (governance and reproducibility) if access exists.
2. **Option 2, laptop GPU,** if the hardware is adequate (to be checked).
3. **Option 4, commercial GPU VM,** is a viable fallback with cost and account approvals; public data only.
4. **Option 5** is case by case.
5. **Option 6** is not recommended (provenance).
6. **Option 1** is suitable for smoke tests only.
7. **Option 7** is excluded unless the constraint changes.

## 4. Decisions needed

1. Which option(s) may be explored, including account creation and spend limits.
2. Confirmation of the laptop's GPU capability (a user-run check).
3. Licence verification of each generator and editor model before any generation.
4. A data-transfer policy for the chosen resource: public licensed sources only.
