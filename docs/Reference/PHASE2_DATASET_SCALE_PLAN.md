# Phase 2 → 3: dataset size plan and compute requirements (D4 proposal, 2026-11-20)

**Status: proposal only. Nothing has been fetched or built beyond the pilot.** The test split stays frozen
(`resources/frozen_test_split.json`: 905 rows, 83 source photos). Expanding the test split would need your separate approval.

## 1. Inputs (measured unless marked *estimate*)
| Quantity | Value | Source |
|---|---|---|
| TGIF photos per split | 1,558 training / 341 validation / 343 test | official COCO-id splits |
| TGIF edits in total | 74,976, i.e. 33.4 per photo (4 variants × bbox/segm × 3 variations) | dataset |
| Edits per unique (original, mask, size) | 3.03 | run 1 |
| Mean file size (PNG) | P 0.84 MB, N 0.82 MB, A 0.83 MB | run 1 |
| Pair + validate (+ diagnostics, change map) | **0.32 s per edit** (1 process, Colab CPU) | run 1: 783 s / 2,466 |
| Matched non-AI edit | **0.52 s per (original, mask)** | run 1: 420 s / 814 |
| Pair acceptance | 98.3 % (spliced ≈ 100 %, regenerated lower) | run 1 |
| TGIF training archives (4 variants + originals) | 54.4 GB, streamed | `reports/tgif_sizes.json` |
| Streaming rate imec → Colab | *not yet measured* (laptop: 5.2 MB/s). Run 2's fetch time will measure it | — |
| Categories | about 50 per split, spread through every archive, in a different order per archive | fetch logs |

Because categories are spread through each archive, **every tier streams almost the whole 54.4 GB once**, whatever
the number of photos kept. Only the files kept count against disk and backup storage.

## 2. Tiers (training split; photos sampled by a stable hash of the COCO id, stratified by category)
*Storage* = kept images (P + N + A). *CPU* = single-process pair/validate + non-AI generation. Colab CPU runtimes have
2 vCPUs, so 2 worker processes would roughly halve it. Implementing that is part of the expansion work.

| Tier | Training photos | P edits (all 3 variations) | Storage, all variations | Storage, 1 of 3 variations kept* | N edits | CPU (1 process) |
|---|---|---|---|---|---|---|
| Pilot (run 1) | 178 | 1,163 | 1.4 GB | — | 385 | 0.3 h |
| **T1** | 400 | ≈ 13.4k | ≈ 15 GB | ≈ 7.7 GB | ≈ 4.4k | ≈ 1.8 h |
| **T2** | 800 | ≈ 26.7k | ≈ 30 GB | ≈ 15 GB | ≈ 8.9k | ≈ 3.6 h |
| **T3** | 1,558 (all) | ≈ 52k | ≈ 59 GB | ≈ 30 GB | ≈ 17.3k | ≈ 7.1 h |

\* TGIF's 3 variations of an edit share the same original and mask; only the generator seed differs. All 3 are still **validated**
(so their rejects are recorded), but only one is **stored** for training, chosen deterministically by hash. This is proposed decision **D5**.
It keeps every photo and mask while cutting storage and per-epoch time by about two-thirds.

Additional data, the same for every tier:
| Item | Size | CPU / time |
|---|---|---|
| Validation split, full (341 photos, 1 of 3 variations) | ≈ 6.6 GB | ≈ 1.5 h; streams ≈ 8 GB |
| Class F, all paired OpenSDI ids after hold-out (≈ 10,560 pairs) | ≈ 2.4 GB | ≈ 20–40 min (streams 5 GB) |
| Class F, run-2 default (3,000 pairs) | ≈ 0.7 GB | ≈ 10–20 min |
| Frozen test split | unchanged (≈ 0.8 GB) | — |

## 3. Constraints
* **Colab session:** the free tier ends sessions after about 12 h and on idle. The pipeline is resumable per unit, so T2 and T3 run across several sessions.
* **VM disk:** the CPU runtime has about 100 GB in total. T3 with all variations (≈ 59 GB plus working space) is too tight; T3 with 1 of 3 variations fits.
* **Persistent store:**
  * Free Google Drive is 15 GB, shared with Gmail. That holds **T1 (1 of 3)**; T2 or T3 would need Google One (100 GB) or a private Hugging Face repo (check your account's private-storage quota).
  * OpenSDI-derived images must stay **private**.
* **Network:** at least one full pass over the 54.4 GB of training archives per tier. At an *assumed* 20–40 MB/s that is 25–45 min. Run 2 measures the real rate.

## 4. Phase 3 training compute (*estimates*, to be measured in Phase 3)
Frozen backbone + light patch head on 512-px tiles, T4 GPU at about 25 tiles/s:
| Tier (1 of 3 variations) | Images per epoch (P + N + A + F + F-source A) | Time per epoch |
|---|---|---|
| T1 | ≈ 4.5k + 4.4k + 0.4k + 2.1k + 2.1k ≈ 13.5k | ≈ 9 min |
| T2 | ≈ 8.9k + 8.9k + 0.8k + 3.5k + 3.5k ≈ 25.6k | ≈ 17 min |
| T3 | ≈ 17.3k + 17.3k + 1.6k + 7.4k + 7.4k ≈ 51k | ≈ 34 min |
Caching frozen-backbone features after the first epoch would make later epochs much faster.

## 5. Recommendation
**T2 with D5 (1 of 3 variations stored), full validation split (1 of 3), and class F at about 3,500 training pairs.**
* That is about 23 GB of kept data in total (15 + 6.6 + about 1.2 for F): about 4.5× the pilot's training photos and every training category.
* It takes about 5 h of CPU in one process, or about 2.5–3 h with two, over 1–2 Colab sessions, plus one 54 GB streaming pass.
* It needs a persistent store larger than free Drive (Google One 100 GB or a private Hugging Face repo).
* If only free Drive is available, use **T1** (≈ 7.7 + 6.6 + 0.8 GB ≈ 15 GB: tight; drop the change maps from the backup).

The expansion runs **after** run 2 passes (class F gate, persistence, reproducibility). Implementing it needs:
1. A photo-id filter in `tgif_fetch` (the current filter is by category).
2. Two-process pairing.
3. Variation selection (D5).
4. Archives per tier.
The frozen test split and its guard stay unchanged.
