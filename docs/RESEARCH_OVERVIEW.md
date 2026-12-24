# Research overview

## What this project studies

This project investigates whether software can distinguish AI-generated or
AI-modified images from authentic photos. The longer-term motivation is to
provide a useful signal to the AAWF workflow. A detector score is only a
technical clue: it is not proof of an image's origin and should not be used by
itself to make consequential decisions.

The research has two related parts:

- A baseline detector trained and tested on CIFAKE, a dataset of small real
  and AI-generated images.
- Phase 2 experiments studying whether global detectors remain reliable when
  images are blurred, resized, recompressed, or otherwise processed.

The experiments compare image features from CLIP and DINOv2 with lower-level
image measurements, reconstruction-based methods, and combinations of these
signals.

## What we have learned

The CIFAKE baseline scored highly on CIFAKE itself (AUC 0.9956), but did not
generalize well to a small, separate sample of real-world photos and AI images.
On that SuSy sample, it incorrectly flagged 93.7% of the real photos at its
chosen threshold. This means the CIFAKE score is a dataset-specific result,
not evidence of a reliable general-purpose detector.

In Phase 2, none of the six experiments met its pre-registered robustness
criteria. The results point to a recurring problem: the models can learn
differences in image smoothness or fine detail that happen to separate the
research datasets. Blur and resizing can make authentic images look more like
the AI examples, while other processing can hide cues in AI images.

Some methods separated clean AI images from authentic photos in the
development data. That result is exploratory and does not establish that the
methods detect AI origin rather than dataset-specific differences. The
available samples are small, and some development and validation data have
been examined across multiple experiments.

## Current status

The research framework and experiment records are documented, but the
detectors are **not ready for general use or AAWF decisions**. No accuracy
claim should be inferred from the synthetic self-test; it checks that code
runs, not that the detector works on real images.

The proposed next steps, including degradation-aware training and a
smoothness-matched dataset pilot, are design proposals only and have not
started. Confirmatory Phase 3 work is not approved.

## Reproducing and reading the work

The public repository includes the code and reports, but not all datasets,
trained weights, or experiment artifacts needed to repeat every result. The
synthetic self-test and Phase 2 unit tests can run from a fresh clone; they do
not reproduce the research findings. See
[`RUNNING_RESEARCH.md`](RUNNING_RESEARCH.md) for setup and availability notes.

For detailed evidence, see the
[Phase 2 consolidated report](../results/reports/PHASE2_CONSOLIDATED_RESEARCH_REPORT.md)
and the [CIFAKE verification report](../results/reports/VERIFICATION_cifake_v1.md).
