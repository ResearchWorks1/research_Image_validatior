# Running and reproducing the research

This guide describes what a new researcher can run from a clean clone of the
public repository and what needs separately approved research artifacts.

## What is available from the clone

| Goal | Available from a fresh clone? | Notes |
|---|---|---|
| Verify the detection module's basic pipeline | Yes | Synthetic-only self-test; not an accuracy result |
| Run Phase 2 unit tests | Yes | 30 tests; no research datasets required |
| Read the reported findings | Yes | Start with the consolidated report and linked validation reports below |
| Retrain/evaluate the CIFAKE baseline | Partially | Notebook is included; CIFAKE data must be obtained separately. Trained weights are not included |
| Re-run complete Phase 2 experiments | No | Requires research datasets, prior run outputs, and generated manifests not included here |

## Local setup and checks

Python 3.11 is used by the core requirements. From a terminal:

```powershell
git clone https://github.com/thanoo120/ResearhNew.git
cd ResearhNew
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ai_detection_module.selftest
.\.venv\Scripts\python.exe tools\test_phase2.py
```

On macOS or Linux, use the equivalent commands:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ai_detection_module.selftest
.venv/bin/python tools/test_phase2.py
```

The self-test trains and evaluates on synthetic images. Its scores only verify
that the code path works; they must not be reported as research performance.
The Phase 2 unit tests check code behavior, not reproduction of the Phase 2
experiments.

For local CPU inference using CLIP and DINOv2 features, install the optional
dependencies with `python -m pip install -r requirements-deep-cpu.txt`. This
downloads PyTorch/Transformers; the first model use also requires network access
to the public model repositories. The standard self-test does not need these
downloads.

## Reproducing the CIFAKE baseline

The notebook [`ai_detection_module/Train_AI_Detector_Colab.ipynb`](../ai_detection_module/Train_AI_Detector_Colab.ipynb)
contains the CIFAKE training and evaluation workflow. Obtain CIFAKE from its
approved source and follow the notebook's data setup. The trained model weights
are deliberately not in this repository. The reported CIFAKE result and its
out-of-distribution limitation are documented in
[`results/reports/VERIFICATION_cifake_v1.md`](../results/reports/VERIFICATION_cifake_v1.md):
the in-distribution AUC was 0.9956, while the SuSy sample false-positive rate
was 93.7%. Do not interpret the CIFAKE score as evidence of general-purpose
AI-image detection.

### Train as a group with Colab

1. Open the [training notebook in Google Colab](https://colab.research.google.com/github/thanoo120/ResearhNew/blob/main/ai_detection_module/Train_AI_Detector_Colab.ipynb)
   and select a T4 GPU runtime.
2. Run the notebook cells in order. It clones the public `main` branch, downloads
   CIFAKE through KaggleHub (a Colab `KAGGLE_API_TOKEN` secret is needed only if
   Kaggle prompts for credentials), trains, evaluates, and offers the resulting
   bundle for download.
3. The default run samples 20,000 training images per class and uses the
   official test split. Keep the recorded split and evaluation protocol intact
   when comparing team runs.
4. Share generated weights or manifests only through the team's approved
   storage. Do not commit them, datasets, or protected test identifiers to GitHub.

The notebook builder is `tools/build_notebook.py`; after editing it, regenerate
the notebook before committing. Its source-loading cell clones this repository,
so collaborators can run the published notebook without a private package ZIP.

## Phase 2 reproducibility

The experiment notebooks and runbooks are retained as research documentation,
but they are not standalone clone-and-run instructions. Complete runs depend
on approved datasets, prior run outputs, and generated resource manifests such
as the frozen split and selection/reference indexes. These assets, model
weights, and Colab package ZIPs are not published. Some ZIPs built in the
original research environment include unreviewed manifests and protected
test identifiers, so do not upload or redistribute those packages. The
repository's `.gitignore` excludes generated local resource JSON files to
reduce accidental publication; it is not a substitute for reviewing staged
files before committing.

To attempt a full reproduction, first obtain the necessary inputs through an
authorized channel and confirm their data-use terms and the held-out-test
protocol with the research owner. Do not reconstruct or publish a protected
test split from results or reports.
